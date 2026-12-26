// The nonlinear unit: lookup (GELU), softmax and LayerNorm, the instructions of chapter 18.
//
//   lookup:     load the table (16 lines),  then all numbers in one pass
//   softmax:    load the table (64 lines),  then for every row: biggest, sum, divide, write
//   LayerNorm:  load the constants (1 + n), then for every row: sums, root and divide, write
//
// It works for the VPU queue and uses the ports of the VPU: only one of the two is busy.
module nonlinear #(
    parameter int LANES = 4,  // numbers per cycle: 1, 2, 4, 8 or 16
    parameter int STEPS = 2   // bits per cycle of the division and the root
) (
    input  logic              clk,
    input  logic              rst,
    input  logic              in_valid,
    output logic              in_ready,
    input  logic [15:0][31:0] in,
    output logic              done,
    // Two ports of the scratchpad: read, write.
    output logic [1:0]        req_valid,
    input  logic [1:0]        req_ready,
    output logic [1:0]        req_write,
    output logic [1:0][ 15:0] req_addr,
    output logic [1:0][  4:0] req_len,
    output logic [1:0][127:0] req_data,
    input  logic [1:0]        rsp_valid,
    input  logic [1:0][127:0] rsp_data
);
  localparam logic [7:0] SOFTMAX = 8'd7, LOOKUP = 8'd8, NORM = 8'd9;  // Opcode in isa.h
  localparam int PLACES     = 8;                                      // vectors on their way
  localparam int LANE_BITS  = $clog2(LANES);
  localparam int LANE_DELAY = 9;                                      // see nonlinear_lane.sv

  // ---- The instruction
  logic [15:0][31:0] instr;
  logic [ 7:0]       op;
  logic              lookup, softmax, norm;
  logic [15:0]       src, params, dst, out_h, out_c, elements, n;
  assign op            = instr[0][7:0];
  assign softmax       = op == SOFTMAX;
  assign lookup        = op == LOOKUP;
  assign norm          = op == NORM;
  assign src           = instr[3][15:0];
  assign {dst, params} = instr[4];
  assign out_h         = instr[6][31:16];
  assign out_c         = instr[7][31:16];
  assign n             = lookup ? elements : out_c;  // for lookup, everything is one long row
  always_ff @(posedge clk) elements <= out_h * instr[7][15:0] * out_c;

  // ---- What to do now. A pass goes over all numbers of a row.
  typedef enum logic [2:0] {IDLE, PREPARE, LOAD, BIGGEST, ADD, DIVIDE, WRITE} state_t;
  state_t state;
  logic   load_end, biggest_end, add_end, divide_end, write_end, last_row;
  logic   begin_pass;                       // first cycle of BIGGEST, ADD or WRITE
  assign in_ready = state == IDLE;
  assign done     = write_end && last_row;
  always_ff @(posedge clk) begin
    begin_pass <= 1'b0;
    if (rst) state <= IDLE;
    else begin
      case (state)
        IDLE:    if (in_valid) state <= PREPARE;
        PREPARE: state <= LOAD;
        LOAD:    if (load_end) {state, begin_pass} <= {lookup ? WRITE : softmax ? BIGGEST : ADD, 1'b1};
        BIGGEST: if (biggest_end) {state, begin_pass} <= {ADD, 1'b1};
        ADD:     if (add_end) state <= DIVIDE;
        DIVIDE:  if (divide_end) {state, begin_pass} <= {WRITE, 1'b1};
        WRITE: begin
          if (done) state <= IDLE;
          else if (write_end) {state, begin_pass} <= {softmax ? BIGGEST : ADD, 1'b1};
        end
        default: state <= IDLE;
      endcase
    end
    if (in_valid && in_ready) instr <= in;
  end

  logic [15:0] rows_left, row_at, valid;  // valid: softmax sees so many numbers of this row
  assign last_row = rows_left == 16'd1;
  always_ff @(posedge clk) begin
    if (state == PREPARE) begin
      rows_left <= lookup ? 16'd1 : out_h;
      row_at    <= src;
      valid     <= instr[2][31:16];
    end else if (write_end) begin
      rows_left <= rows_left - 16'd1;
      row_at    <= row_at + n;
      valid     <= valid + 16'd1;
    end
  end

  // ---- Read: the table, or the row from its beginning. `places` makes sure that every answer has a
  // place in the queue behind it, and every result a place in the queue at the end.
  logic [15:0] ask_at, ask_left;  // bytes
  logic [ 3:0] places;
  logic        ask, give_back;
  assign req_valid[0] = ask_left != 0 && !begin_pass && (state == LOAD || places != 0) && !rst;
  assign req_addr[0]  = ask_at;
  assign req_len[0]   = ask_left < 16'd16 ? ask_left[4:0] : 5'd16;
  assign ask          = req_valid[0] && req_ready[0];
  always_ff @(posedge clk) begin
    if (rst) ask_left <= '0;
    else if (state == PREPARE) ask_left <= lookup ? 16'd256 : softmax ? 16'd1024 : 16'd16 + (out_c << 4);
    else if (begin_pass) ask_left <= n;
    else if (ask) ask_left <= ask_left - 16'(req_len[0]);

    if (state == PREPARE) ask_at <= params;
    else if (begin_pass) ask_at <= row_at;
    else if (ask) ask_at <= ask_at + 16'd16;

    if (rst) places <= 4'(PLACES);
    else places <= places - 4'(ask && state != LOAD) + 4'(give_back);
  end

  // ---- LOAD: LayerNorm has eps in front, then one line per channel. The lanes take turns, so that
  // the lanes 0, 1, 2, ... later get the channels 0, 1, 2, ... in the same cycle.
  logic             header;
  logic [ 8:0]      line, lines;
  logic [ 5:0]      load_line;
  logic [LANES-1:0] load;
  logic [63:0]      eps;
  assign lines     = lookup ? 9'd16 : softmax ? 9'd64 : out_c[8:0];
  assign load_line = norm ? 6'(line >> LANE_BITS) : line[5:0];
  for (genvar i = 0; i < LANES; i++) begin : g_load
    assign load[i] = state == LOAD && rsp_valid[0] && !header && (!norm || (line & 9'(LANES - 1)) == 9'(i));
  end
  assign load_end = load != 0 && line == lines - 9'd1;
  always_ff @(posedge clk) begin
    if (state == PREPARE) {header, line} <= {norm, 9'd0};
    else if (state == LOAD && rsp_valid[0]) begin
      if (header) eps <= {1'b0, rsp_data[0][63:32], 31'd0} + 64'(rsp_data[0][31:0]);
      if (header) header <= 1'b0;
      else line <= line + 9'd1;
    end
  end

  // ---- The queue of vectors, and `index`: the first number that the lanes take now.
  logic         x_valid, x_take;
  logic [127:0] x;
  logic [ 15:0] index;
  logic         running, row_end, vector_end, send;
  stream_fifo #(.WIDTH(128), .DEPTH(PLACES)) vectors (
      .clk, .rst, .in_valid(rsp_valid[0] && state != LOAD), .in_ready(), .in_data(rsp_data[0]),
      .out_valid(x_valid), .out_ready(x_take), .out_data(x)
  );
  assign running    = x_valid && !begin_pass;
  assign send       = running && state != BIGGEST;            // LANES numbers per cycle
  assign row_end    = 17'(index) + 17'(LANES) >= 17'(n);
  assign vector_end = row_end || (&(index[3:0] | 4'(LANES - 1)));
  assign x_take     = running && (state == BIGGEST || vector_end);
  always_ff @(posedge clk) begin
    if (begin_pass) index <= '0;
    else if (x_take && state == BIGGEST) index <= index + 16'd16;
    else if (send) index <= index + 16'(LANES);
  end

  // ---- BIGGEST: 16 numbers per cycle. Numbers that softmax must not see count as -128.
  logic signed [7:0] biggest, best;
  always_comb begin
    best = biggest;
    for (int i = 0; i < 16; i++) begin
      if (index + 16'(i) < valid && signed'(x[8*i+:8]) > best) best = signed'(x[8*i+:8]);
    end
  end
  assign biggest_end = state == BIGGEST && x_take && 17'(index) + 17'd16 >= 17'(n);
  always_ff @(posedge clk) begin
    if (begin_pass && state == BIGGEST) biggest <= -8'sd128;
    else if (x_take && state == BIGGEST) biggest <= best;
  end

  // ---- The lanes
  logic signed [LANES-1:0][31:0] term;
  logic        [LANES-1:0][63:0] square;
  logic        [LANES-1:0][ 7:0] out;
  logic signed [35:0]            s1;
  logic        [63:0]            s2;
  logic        [31:0]            factor;
  logic        [ 5:0]            shift;
  logic        [ 4:0]            k;
  for (genvar i = 0; i < LANES; i++) begin : g_lane
    nonlinear_lane lane (
        .clk, .load(load[i]), .load_line, .load_data(rsp_data[0]),
        .x(x[8*(index[3:0]+4'(i))+:8]), .active(send && index + 16'(i) < (softmax ? valid : n)),
        .channel(6'(index >> LANE_BITS)), .lookup, .norm, .adding(state == ADD),
        .biggest, .n, .s1, .factor, .shift, .term(term[i]), .square(square[i]), .out(out[i])
    );
  end

  // Labels travel next to the numbers.
  logic [LANE_DELAY:1] sent, sent_row_end;
  always_ff @(posedge clk) begin
    if (rst) sent <= '0;
    else sent <= {sent[LANE_DELAY-1:1], send};
    sent_row_end <= {sent_row_end[LANE_DELAY-1:1], row_end};
  end

  // ---- ADD: the sums of the row. Softmax uses only the first one.
  logic signed [35:0] terms;
  logic        [63:0] squares;
  always_comb begin
    terms   = '0;
    squares = '0;
    for (int i = 0; i < LANES; i++) begin
      terms   = terms + 36'(signed'(term[i]));
      squares = squares + square[i];
    end
  end
  always_ff @(posedge clk) begin
    if (begin_pass && state == ADD) {s1, s2} <= '0;
    else if (state == ADD) begin
      if (sent[3]) s1 <= s1 + terms;
      if (sent[5]) s2 <= s2 + squares;
    end
    add_end <= state == ADD && sent[5] && sent_row_end[5];
  end

  // ---- DIVIDE
  divide_root #(.STEPS(STEPS)) slow (
      .clk, .rst, .start(add_end && state == ADD), .norm, .sum(s1[31:0]), .n, .s1, .s2, .eps, .done(divide_end), .factor, .k
  );
  assign shift = norm ? 6'd45 - {1'b0, k} : 6'd40;  // 45 = 61 - kNormBits

  // ---- WRITE: collect 16 results, put them into a queue, write them.
  logic [  3:0] place;     // where the next results go
  logic [127:0] collected;
  logic         full, result_valid, wrote;
  logic [ 15:0] write_at, write_left;
  assign full = place == 4'(16 - LANES) || sent_row_end[LANE_DELAY];
  logic         full_now, collecting;
  assign collecting = sent[LANE_DELAY] && state == WRITE;
  logic [127:0] with_new;
  always_comb begin
    with_new = collected;
    for (int i = 0; i < LANES; i++) with_new[8*(place+4'(i))+:8] = out[i];
  end
  assign full_now = collecting && full;
  always_ff @(posedge clk) begin
    if (begin_pass) place <= '0;
    else if (collecting) place <= full ? 4'd0 : place + 4'(LANES);
    if (collecting) collected <= with_new;
  end
  stream_fifo #(.WIDTH(128), .DEPTH(PLACES)) results (
      .clk, .rst, .in_valid(full_now), .in_ready(), .in_data(with_new),
      .out_valid(result_valid), .out_ready(req_ready[1]), .out_data(req_data[1])
  );
  assign req_valid[1] = result_valid && !rst;
  assign req_addr[1]  = write_at;
  assign req_len[1]   = write_left < 16'd16 ? write_left[4:0] : 5'd16;
  assign wrote        = req_valid[1] && req_ready[1];
  assign write_end    = wrote && write_left <= 16'd16;
  always_ff @(posedge clk) begin
    if (state == PREPARE) write_at <= dst;
    else if (wrote) write_at <= write_at + 16'(req_len[1]);
    if (begin_pass) write_left <= n;
    else if (wrote) write_left <= write_left - 16'd16;
  end

  assign give_back   = state == WRITE ? wrote : x_take;
  assign req_write   = 2'b10;
  assign req_data[0] = '0;
endmodule
