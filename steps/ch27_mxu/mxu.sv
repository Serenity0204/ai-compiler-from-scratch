// The matrix unit: executes one Conv instruction after the other.
//
//   scratchpad -> mxu_input -> systolic_array -> accumulator -> mxu_output -> scratchpad
module mxu (
    input  logic              clk,
    input  logic              rst,
    // One instruction, see instruction.h. `done` is 1 for one cycle when its last result was written.
    input  logic              in_valid,
    output logic              in_ready,
    input  logic [15:0][31:0] in,  // other engines use the other fields
    output logic              done,
    // Three ports of the scratchpad: weights, inputs, and results together with parameters.
    output logic [2:0]        req_valid,
    input  logic [2:0]        req_ready,
    output logic [2:0]        req_write,
    output logic [2:0][ 15:0] req_addr,
    output logic [2:0][  4:0] req_len,
    output logic [2:0][127:0] req_data,
    input  logic [2:0]        rsp_valid,
    input  logic [2:0][127:0] rsp_data
);
  // ---- Take an instruction, wait a few cycles until the products below are ready, start.
  logic [15:0][31:0] instr;
  logic              busy;
  logic [2:0]        prepare;
  logic              start;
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

  logic [15:0] src, src2, params, dst, in_h, in_w, in_c, out_h, out_w, out_c;
  logic [15:0] kernel, stride, pad_top, pad_left, strip_rows, strips;
  logic [ 7:0] clamp_min, clamp_max;
  assign {stride, kernel}         = {16'(instr[0][31:24]), 16'(instr[0][23:16])};
  assign {src2, src}              = instr[3];
  assign {dst, params}            = instr[4];
  assign {in_w, in_h}             = instr[5];
  assign {out_h, in_c}            = instr[6];
  assign {out_c, out_w}           = instr[7];
  assign {pad_left, pad_top}      = {16'(instr[8][15:8]), 16'(instr[8][7:0])};
  assign {clamp_max, clamp_min}   = instr[8][31:16];
  assign {strips, strip_rows}     = instr[12];

  logic [15:0] in_row, out_row, kernel_row, kernel_all;
  always_ff @(posedge clk) begin
    in_row     <= in_w * in_c;
    out_row    <= out_w * out_c;
    kernel_row <= kernel * in_c;
    kernel_all <= kernel * kernel_row;
  end

  // ---- The two halves of the accumulator go around: filled by the array, then emptied by the output.
  logic [1:0] halves;  // in use
  logic       strip_begins, strip_written, strip_ready;
  always_ff @(posedge clk) begin
    if (rst || start) halves <= '0;
    else halves <= halves + 2'(strip_begins) - 2'(strip_written);
  end

  logic         load_valid, x_valid, x_take;
  logic [3:0]   load_col;
  logic [127:0] load_w, x;
  logic [ 9:0]  x_label, sum_label;  // {first, strip_end, half, pixel}
  logic         running;             // no requests before `start`
  always_ff @(posedge clk) begin
    if (rst || done) running <= 1'b0;
    else if (start) running <= 1'b1;
  end

  mxu_input feed (
      .clk, .rst(rst || !running), .start, .src, .weights(src2),
      .in_h, .in_w, .in_c, .out_h, .out_w, .out_c, .kernel, .stride, .pad_top, .pad_left,
      .strip_rows, .strips, .in_row, .kernel_row, .kernel_all,
      .half_free(halves != 2'd2), .strip_begins,
      .req_valid(req_valid[1:0]), .req_ready(req_ready[1:0]), .req_addr(req_addr[1:0]), .req_len(req_len[1:0]),
      .rsp_valid(rsp_valid[1:0]), .rsp_data(rsp_data[1:0]),
      .load_valid, .load_col, .load_w, .x_valid, .x_take, .x,
      .x_first(x_label[9]), .x_strip_end(x_label[8]), .x_half(x_label[7]), .x_pixel(x_label[6:0])
  );
  assign req_write[1:0] = 2'b00;
  assign req_data[1:0]  = '0;

  logic              sum_valid;
  logic [15:0][19:0] sum;
  systolic_array #(.ROWS(16), .COLS(16), .SUM_BITS(20)) array (
      .clk, .rst(rst || start), .in_valid(x_valid), .in_take(x_take), .in_x(x),
      .load_valid, .load_col, .load_w, .out_valid(sum_valid), .out_sum(sum)
  );
  delay #(.WIDTH(10), .CYCLES(31)) beside_the_array (
      .clk, .rst(rst || start), .in(x_label), .out(sum_label)
  );

  logic              read, read_half;
  logic [6:0]        read_pixel;
  logic [15:0][31:0] total;
  accumulator #(.COLS(16), .SUM_BITS(20)) accumulate (
      .clk, .rst(rst || start), .in_valid(sum_valid), .in_first(sum_label[9]), .in_half(sum_label[7]),
      .in_pixel(sum_label[6:0]), .in_sum(sum), .read, .read_half, .read_pixel, .total
  );
  // The last total is written one cycle after the last sum arrived.
  always_ff @(posedge clk) strip_ready <= sum_valid && sum_label[8] && !rst;

  mxu_output finish (
      .clk, .rst(rst || !running), .start, .params, .dst, .out_h, .out_w, .out_c, .strip_rows, .strips, .out_row,
      .clamp_min, .clamp_max, .strip_ready, .strip_written, .read, .read_half, .read_pixel, .total, .done,
      .req_valid(req_valid[2]), .req_ready(req_ready[2]), .req_write(req_write[2]), .req_addr(req_addr[2]),
      .req_len(req_len[2]), .req_data(req_data[2]), .rsp_valid(rsp_valid[2]), .rsp_data(rsp_data[2][95:0])
  );
endmodule
