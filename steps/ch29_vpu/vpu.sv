// The vector unit: add, relu, and pooling, 16 numbers per cycle.
//
//   scratchpad -> vpu_input -> max or sum of the window -> 16 x vpu_lane -> scratchpad
module vpu (
    input  logic              clk,
    input  logic              rst,
    // One instruction, see instruction.h. `done` is 1 for one cycle when its last result was written.
    input  logic              in_valid,
    output logic              in_ready,
    input  logic [15:0][31:0] in,
    output logic              done,
    // Three ports of the scratchpad: first input, second input, result.
    output logic [2:0]        req_valid,
    input  logic [2:0]        req_ready,
    output logic [2:0]        req_write,
    output logic [2:0][ 15:0] req_addr,
    output logic [2:0][  4:0] req_len,
    output logic [2:0][127:0] req_data,
    input  logic [2:0]        rsp_valid,
    input  logic [2:0][127:0] rsp_data
);
  localparam logic [7:0] ADD = 8'd3, RELU = 8'd4, MAX_POOL = 8'd5, AVG_POOL = 8'd6;  // Opcode in isa.h

  // ---- Take an instruction, wait until the products below are ready, start.
  logic [15:0][31:0] instr;
  logic              busy, start;
  logic [2:0]        prepare;
  assign in_ready = !busy;
  assign start    = prepare == 3'd1;
  always_ff @(posedge clk) begin
    if (rst) begin
      busy    <= 1'b0;
      prepare <= '0;
    end else if (in_valid && in_ready) begin
      busy    <= 1'b1;
      prepare <= 3'd5;
    end else begin
      if (prepare != 0) prepare <= prepare - 3'd1;
      if (done) busy <= 1'b0;
    end
    if (in_valid && in_ready) instr <= in;
  end

  logic [ 7:0] op;
  logic        per_channel, pool, plain;
  logic [15:0] src, src2, params, dst, in_h, in_w, in_c, out_h, out_w, out_c;
  logic [15:0] kernel, stride, pad_top, pad_left;
  assign op                       = instr[0][7:0];
  assign per_channel              = op == ADD && instr[0][8];
  assign pool                     = op == MAX_POOL || op == AVG_POOL;
  assign plain                    = !pool && !per_channel;
  assign {stride, kernel}         = {16'(instr[0][31:24]), 16'(instr[0][23:16])};
  assign {src2, src}              = instr[3];
  assign {dst, params}            = instr[4];
  assign {in_w, in_h}             = instr[5];
  assign {out_h, in_c}            = instr[6];
  assign {out_c, out_w}           = instr[7];
  assign {pad_left, pad_top}      = {16'(instr[8][15:8]), 16'(instr[8][7:0])};

  logic [15:0] in_row, out_row, pixels, elements, row_step, column_step, above, before_row, first_pixel;
  always_ff @(posedge clk) begin
    in_row      <= in_w * in_c;
    out_row     <= out_w * out_c;
    pixels      <= out_h * out_w;
    elements    <= pixels * out_c;
    row_step    <= stride * in_row;
    column_step <= stride * in_c;
    above       <= pad_top * in_row;
    before_row  <= pad_left * in_c;
    first_pixel <= src - above - before_row;
  end

  // ---- The loops. Three kinds of instructions, the same circuit:
  //   pool:         for row, column, 16 channels, kernel row, kernel column
  //   per channel:  for 16 channels, pixel
  //   plain:        for 16 numbers
  logic [15:0]           groups, vectors;
  logic [4:0][15:0]      count, base;
  logic [4:0][4:0][15:0] strides;
  assign groups  = 16'((17'(out_c) + 17'd15) >> 4);
  assign vectors = 16'((17'(elements) + 17'd15) >> 4);
  always_comb begin
    count      = {16'd1, 16'd1, 16'd1, 16'd1, vectors};
    base       = {dst, 16'd0, 16'd0, 16'd0, src};
    strides    = '0;
    strides[0] = {16'd0, 16'd0, 16'd16, 16'd0, 16'd16};  // address of the input
    strides[1] = {16'd0, 16'd0, 16'd16, 16'd0, 16'd16};  // channel
    strides[4] = strides[0];                             // address of the result
    if (per_channel) begin
      count         = {16'd1, 16'd1, groups, 16'd1, pixels};
      strides[0][0] = out_c;
      strides[1][0] = 16'd0;
      strides[4][0] = out_c;
    end
    if (pool) begin
      count      = {out_h, out_w, groups, kernel, kernel};
      base       = {dst, -pad_left, -pad_top, 16'd0, first_pixel};
      strides[0] = {row_step, column_step, 16'd16, in_row, in_c};
      strides[1] = {16'd0, 16'd0, 16'd16, 16'd0, 16'd0};
      strides[2] = {stride, 16'd0, 16'd0, 16'd1, 16'd0};  // row of the image
      strides[3] = {16'd0, stride, 16'd0, 16'd0, 16'd1};  // column of the image
      strides[4] = {out_row, out_c, 16'd16, 16'd0, 16'd0};
    end
  end

  logic              x_valid, constants, in_image, first, last, all_end, move;
  logic [1:0][127:0] x;
  logic [ 2:0]       pair;
  logic [15:0]       x_address;
  logic [ 4:0]       x_len;
  vpu_input input_side (
      .clk, .rst, .start, .count, .base, .stride(strides), .channels(plain ? elements : out_c),
      .pool, .in_h, .in_w, .two_inputs(op == ADD), .to_b(src2 - src), .per_channel, .params,
      .req_valid(req_valid[1:0]), .req_ready(req_ready[1:0]), .req_addr(req_addr[1:0]), .req_len(req_len[1:0]),
      .rsp_valid(rsp_valid[1:0]), .rsp_data(rsp_data[1:0]),
      .out_valid(x_valid), .out_ready(move), .out_data(x), .out_constants(constants), .out_pair(pair),
      .out_in_image(in_image), .out_first(first), .out_last(last),
      .out_address(x_address), .out_len(x_len), .out_all_end(all_end)
  );

  // ---- The constants of the lanes. Relu and maximum only need the clamp: a * 2 / 2 = a.
  logic [15:0][31:0] mult_a, mult_b;
  logic [15:0][ 5:0] shift;
  logic [ 7:0]       lo, hi;
  logic              only_clamp;
  assign only_clamp = op == RELU || op == MAX_POOL;
  always_ff @(posedge clk) begin
    if (start) begin
      mult_a <= {16{only_clamp ? 32'd2 : instr[9]}};
      mult_b <= {16{op == ADD ? instr[10] : 32'd0}};
      shift  <= {16{only_clamp ? 6'd1 : instr[11][5:0]}};
      lo     <= op == RELU ? 8'd0 : instr[8][23:16];
      hi     <= op == RELU ? 8'd127 : instr[8][31:24];
    end else if (move && x_valid && constants) begin
      for (int second = 0; second < 2; second++) begin
        mult_a[{pair, second[0]}] <= x[second][31:0];
        mult_b[{pair, second[0]}] <= x[second][63:32];
        shift[{pair, second[0]}]  <= x[second][69:64];
      end
    end
  end

  // ---- Collect a window: its maximum or its sum. Without pooling the window has one number.
  logic [15:0][15:0] window;
  logic [15:0][ 7:0] b;
  logic              window_valid;
  for (genvar i = 0; i < 16; i++) begin : g_lane
    logic signed [15:0] number, old;
    assign number = in_image ? 16'(signed'(x[0][8*i+:8])) : (op == MAX_POOL ? -16'sd128 : 16'sd0);
    assign old    = signed'(window[i]);
    always_ff @(posedge clk) begin
      if (move && x_valid && !constants) begin
        if (first) window[i] <= number;
        else if (op == MAX_POOL) window[i] <= number > old ? number : old;
        else window[i] <= number + old;
        b[i] <= x[1][8*i+:8];
      end
    end
    vpu_lane lane (
        .clk, .move, .a(window[i]), .b(b[i]), .mult_a(mult_a[i]), .mult_b(mult_b[i]), .shift(shift[i]),
        .lo, .hi, .out(req_data[2][8*i+:8])
    );
  end

  // ---- The labels travel next to the numbers: one register for the window, three for the lanes.
  logic [3:0]       valid;
  logic [3:0][21:0] label;
  logic             label_end;
  assign window_valid = move && x_valid && !constants && last;
  always_ff @(posedge clk) begin
    if (rst || start) valid <= '0;
    else if (move) valid <= {valid[2:0], window_valid};
    if (move) label <= {label[2:0], x_address, x_len, all_end};
  end

  assign move         = !valid[3] || req_ready[2];
  assign req_valid[2] = valid[3] && !rst;
  assign req_write    = 3'b100;
  assign {req_addr[2], req_len[2], label_end} = label[3];
  assign req_data[1:0] = '0;
  assign done         = req_valid[2] && req_ready[2] && label_end;
endmodule
