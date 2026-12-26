// The first half of the MXU: reads weights and inputs from the scratchpad and feeds the array.
//
//   for every group of 16 output channels
//     for every strip of rows (at most 128 pixels, more do not fit into the accumulator)
//       for every position (kh, kw) in the kernel, for every group of 16 input channels
//         load 16 x 16 weights                                       <- port 0
//         for every pixel of the strip: send 16 inputs to the array  <- port 1
//
// Both jobs run at the same time: weights are loaded one set ahead.
module mxu_input (
    input  logic              clk,
    input  logic              rst,
    input  logic              start,
    // The instruction. Everything stays the same until the last result is written.
    input  logic [15:0]       src, weights,
    input  logic [15:0]       in_h, in_w, in_c, out_h, out_w, out_c,
    input  logic [15:0]       kernel, stride, pad_top, pad_left,
    input  logic [15:0]       strip_rows, strips,
    input  logic [15:0]       in_row,          // in_w * in_c
    input  logic [15:0]       kernel_row,      // kernel * in_c
    input  logic [15:0]       kernel_all,      // kernel * kernel * in_c
    input  logic              half_free,       // the accumulator has room for another strip
    output logic              strip_begins,
    // Reading the scratchpad: port 0 for weights, port 1 for inputs.
    output logic [1:0]        req_valid,
    input  logic [1:0]        req_ready,
    output logic [1:0][15:0]  req_addr,
    output logic [1:0][ 4:0]  req_len,
    input  logic [1:0]        rsp_valid,
    input  logic [1:0][127:0] rsp_data,
    // To the systolic array.
    output logic              load_valid,
    output logic [3:0]        load_col,
    output logic [127:0]      load_w,
    output logic              x_valid,
    output logic              x_take,
    output logic [127:0]      x,
    // What the accumulator must know about this vector.
    output logic              x_first,         // first sum of this pixel
    output logic              x_strip_end,     // last sum of the last pixel of a strip
    output logic              x_half,
    output logic [6:0]        x_pixel
);
  // min(16, size - used): the last group of channels may be smaller.
  function automatic logic [4:0] up_to_16(input logic [15:0] size, input logic [15:0] used);
    logic [15:0] left;
    left = size - used;
    up_to_16 = left > 16'd16 ? 5'd16 : left[4:0];
  endfunction

  logic [15:0] in_groups, out_groups;
  assign in_groups  = (in_c + 16'd15) >> 4;
  assign out_groups = (out_c + 16'd15) >> 4;

  // ---- Weights: one column of the array per cycle.
  // Loops, from inside: column, input channels, kw, kh, strip, output channels.
  logic [3:0][15:0] w;  // address, first input channel, first output channel, column
  logic [5:0]       w_last;
  logic             w_step, w_done;
  logic [4:0]       columns;
  assign columns = up_to_16(out_c, w[2]);

  loop_nest #(.LOOPS(6), .VALUES(4)) weight_loops (
      .clk, .start, .step(w_step),
      .count({out_groups, strips, kernel, kernel, in_groups, 16'(columns)}),
      .base({16'd0, 16'd0, 16'd0, weights}),
      .stride({{16'd0, 16'd0, 16'd0, 16'd0, 16'd0, 16'd1},
               {16'd16, 16'd0, 16'd0, 16'd0, 16'd0, 16'd0},
               {16'd0, 16'd0, 16'd0, 16'd0, 16'd16, 16'd0},
               {kernel_all << 4, 16'd0, kernel_row, in_c, 16'd16, kernel_all}}),
      .value(w), .first(), .last(w_last), .done(w_done)
  );

  logic set_waiting;  // a complete set of weights waits in the array: no room for another one
  assign req_valid[0] = !w_done && !set_waiting && !rst;
  assign req_addr[0]  = w[0];
  assign req_len[0]   = up_to_16(in_c, w[1]);
  assign w_step       = req_valid[0] && req_ready[0];

  always_ff @(posedge clk) load_col <= w[3][3:0];
  assign load_valid = rsp_valid[0];
  assign load_w     = rsp_data[0];

  // ---- Inputs: one pixel per cycle.
  // Loops, from inside: column of the output, row, input channels, kw, kh, strip, output channels.
  logic [5:0][15:0] v;
  logic [6:0]       v_first, v_last;
  logic             v_step, v_done;
  logic [15:0]      address, row, col, channel, pixel, strip_start, rows_left, rows;
  assign {strip_start, pixel, channel, col, row, address} = v;
  assign rows_left = out_h - strip_start;
  assign rows      = rows_left < strip_rows ? rows_left : strip_rows;

  logic [15:0] down, strip_down;  // one output row down is `stride` input rows down
  always_ff @(posedge clk) begin
    down       <= stride * in_row;
    strip_down <= strip_rows * down;
  end

  loop_nest #(.LOOPS(7), .VALUES(6)) input_loops (
      .clk, .start, .step(v_step),
      .count({out_groups, strips, kernel, kernel, in_groups, rows, out_w}),
      .base({16'd0, 16'd0, 16'd0, -pad_left, -pad_top, src - pad_top * in_row - pad_left * in_c}),
      .stride({{16'd0, strip_rows, 16'd0, 16'd0, 16'd0, 16'd0, 16'd0},
               {16'd0, 16'd0, 16'd0, 16'd0, 16'd0, out_w, 16'd1},
               {16'd0, 16'd0, 16'd0, 16'd0, 16'd16, 16'd0, 16'd0},
               {16'd0, 16'd0, 16'd0, 16'd1, 16'd0, 16'd0, stride},
               {16'd0, strip_rows * stride, 16'd1, 16'd0, 16'd0, stride, 16'd0},
               {16'd0, strip_down, in_row, in_c, 16'd16, down, stride * in_c}}),
      .value(v), .first(v_first), .last(v_last), .done(v_done)
  );

  logic new_set, new_strip, in_image, go;
  assign new_set   = &v_first[1:0];              // the first vector that uses these weights
  assign new_strip = &v_first[4:0];              // ... and the first one of a strip
  assign in_image  = row < in_h && col < in_w;   // negative numbers look very large here
  assign go        = !v_done && !rst && (!new_set || set_waiting) && (!new_strip || half_free);
  assign v_step    = go && (!in_image || req_ready[1]);  // outside of the image: zeros, nothing to read
  assign strip_begins = v_step && new_strip;

  assign req_valid[1] = go && in_image;
  assign req_addr[1]  = address;
  assign req_len[1]   = up_to_16(in_c, channel);

  logic half;
  always_ff @(posedge clk) begin
    if (rst || start) set_waiting <= 1'b0;
    else if (w_step && (&w_last[0])) set_waiting <= 1'b1;
    else if (v_step && new_set) set_waiting <= 1'b0;

    if (rst || start) half <= 1'b0;
    else if (v_step && (&v_last[4:0])) half <= !half;

    // The answer comes one cycle after the request; everything else waits for it here.
    x_valid     <= v_step;
    x_take      <= new_set;
    x_first     <= &v_first[4:2];
    x_strip_end <= &v_last[4:0];
    x_half      <= half;
    x_pixel     <= pixel[6:0];
  end
  assign x = rsp_valid[1] ? rsp_data[1] : '0;
endmodule
