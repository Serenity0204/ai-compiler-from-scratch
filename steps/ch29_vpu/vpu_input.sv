// The front of the vector unit: reads one or two vectors with up to 16 numbers for every step.
//
// A step is one iteration of the loops, or the loading of the constants of two channels. All steps
// leave this module in the order in which they were asked for, together with a label.
module vpu_input (
    input  logic                  clk,
    input  logic                  rst,
    input  logic                  start,
    // The loops, prepared by vpu.sv. Values: address of a, channel, row, column, address of the result.
    input  logic [4:0][15:0]      count,
    input  logic [4:0][15:0]      base,
    input  logic [4:0][4:0][15:0] stride,
    input  logic [15:0]           channels,     // where the channel loop ends
    input  logic                  pool,         // the row and the column may be outside of the image
    input  logic [15:0]           in_h,
    input  logic [15:0]           in_w,
    input  logic                  two_inputs,
    input  logic [15:0]           to_b,         // from the address of a to the address of b
    input  logic                  per_channel,  // load constants before every 16 channels
    input  logic [15:0]           params,
    // Two ports of the scratchpad.
    output logic [1:0]            req_valid,
    input  logic [1:0]            req_ready,
    output logic [1:0][15:0]      req_addr,
    output logic [1:0][ 4:0]      req_len,
    input  logic [1:0]            rsp_valid,
    input  logic [1:0][127:0]     rsp_data,
    // The steps.
    output logic                  out_valid,
    input  logic                  out_ready,
    output logic [1:0][127:0]     out_data,
    output logic                  out_constants,  // these are constants, not numbers
    output logic [2:0]            out_pair,       // ... of the channels 2 * pair and 2 * pair + 1
    output logic                  out_in_image,
    output logic                  out_first,      // of a window; without pooling every step is a window
    output logic                  out_last,
    output logic [15:0]           out_address,    // for the result
    output logic [ 4:0]           out_len,
    output logic                  out_all_end
);
  // ---- The loops. From inside: column and row of the window, channels, column and row of the image.
  logic [4:0][15:0] v;
  logic [4:0]       first, last;
  logic             step, loop_step, loops_done;
  loop_nest #(.LOOPS(5), .VALUES(5)) loops (
      .clk, .start, .step(loop_step), .count, .base, .stride, .value(v), .first, .last, .done(loops_done)
  );
  logic [15:0] channels_left;
  logic [ 4:0] len;
  assign channels_left = channels - v[1];
  assign len           = channels_left < 16'd16 ? channels_left[4:0] : 5'd16;

  // ---- Before the first numbers of a group of channels: its constants, two channels per step.
  logic        loaded;       // the constants of this group were asked for
  logic [ 2:0] pair;
  logic [15:0] params_at;
  logic        constants, last_pair, lonely;
  assign constants = per_channel && first[0] && !loaded;
  assign last_pair = {1'b0, pair, 1'b0} + 5'd2 >= len;
  assign lonely    = {1'b0, pair, 1'b0} + 5'd1 == len;  // the second channel of this pair does not exist
  assign loop_step = step && !constants;

  always_ff @(posedge clk) begin
    if (start) begin
      loaded    <= 1'b0;
      pair      <= '0;
      params_at <= params;
    end else if (step && constants) begin
      loaded    <= last_pair;
      pair      <= last_pair ? 3'd0 : pair + 3'd1;
      params_at <= params_at + 16'd24;
    end else if (step) begin
      loaded <= loaded && !last[0];
    end
  end

  // ---- Every step may ask both ports. It is over when both have accepted.
  localparam int PLACES = 4;
  logic [2:0] places;
  logic       running, in_image;
  logic [1:0] needs, accepted;
  assign in_image = !pool || (v[2] < in_h && v[3] < in_w);  // negative numbers look very large here
  assign needs    = constants ? 2'b11 : {two_inputs, in_image};

  assign req_valid = (running && !loops_done && places != 0 && !rst) ? needs & ~accepted : 2'b00;
  assign req_addr  = constants ? {lonely ? params_at : params_at + 16'd12, params_at} : {v[0] + to_b, v[0]};
  assign req_len   = constants ? {5'd12, 5'd12} : {len, len};
  assign step      = running && !loops_done && places != 0 && !rst && ((needs & ~accepted & ~req_ready) == 0);

  always_ff @(posedge clk) begin
    if (rst || start) accepted <= '0;
    else if (step) accepted <= '0;
    else accepted <= accepted | (req_valid & req_ready);

    if (rst) running <= 1'b0;
    else if (start) running <= 1'b1;

    if (rst) places <= 3'(PLACES);
    else places <= places - 3'(step) + 3'(out_valid && out_ready);
  end

  // ---- Queues: one for the labels, one for the answers of each port.
  localparam int LABEL = 31;
  logic       label_valid;
  logic [1:0] out_needs, data_valid;
  stream_fifo #(.WIDTH(LABEL), .DEPTH(PLACES)) labels (
      .clk, .rst, .in_valid(step), .in_ready(),
      .in_data({needs, constants, pair, in_image, !pool || (&first[1:0]), !pool || (&last[1:0]), v[4], len, (&last) && !constants}),
      .out_valid(label_valid), .out_ready(out_valid && out_ready),
      .out_data({out_needs, out_constants, out_pair, out_in_image, out_first, out_last, out_address, out_len, out_all_end})
  );
  for (genvar p = 0; p < 2; p++) begin : g_port
    stream_fifo #(.WIDTH(128), .DEPTH(PLACES)) answers (
        .clk, .rst, .in_valid(rsp_valid[p]), .in_ready(), .in_data(rsp_data[p]),
        .out_valid(data_valid[p]), .out_ready(out_valid && out_ready && out_needs[p]), .out_data(out_data[p])
    );
  end
  assign out_valid = label_valid && ((out_needs & ~data_valid) == 0);
endmodule
