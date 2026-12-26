// The second half of the MXU: totals -> int8 -> scratchpad.
//
// For every finished strip: add the bias, requantize 16 channels at once, write 16 bytes per cycle.
// The same port reads the parameters {bias, mult, shift} of the next output channels in between.
module mxu_output (
    input  logic               clk,
    input  logic               rst,
    input  logic               start,
    input  logic [15:0]        params, dst,
    input  logic [15:0]        out_h, out_w, out_c,
    input  logic [15:0]        strip_rows, strips,
    input  logic [15:0]        out_row,         // out_w * out_c
    input  logic signed [7:0]  clamp_min, clamp_max,
    // The accumulator.
    input  logic               strip_ready,     // a strip is complete, both halves in turn
    output logic               strip_written,   // its half is free again
    output logic               read,
    output logic               read_half,
    output logic [6:0]         read_pixel,
    input  logic [15:0][31:0]  total,
    output logic               done,            // the last result was written
    // The scratchpad.
    output logic               req_valid,
    input  logic               req_ready,
    output logic               req_write,
    output logic [15:0]        req_addr,
    output logic [ 4:0]        req_len,
    output logic [127:0]       req_data,
    input  logic               rsp_valid,
    input  logic [95:0]        rsp_data
);
  function automatic logic [4:0] up_to_16(input logic [15:0] size, input logic [15:0] used);
    logic [15:0] left;
    left = size - used;
    up_to_16 = left > 16'd16 ? 5'd16 : left[4:0];
  endfunction

  logic [15:0] out_groups;
  assign out_groups = (out_c + 16'd15) >> 4;

  // ---- Parameters. Two sets, so that the next one is there in time.
  logic [2:0][15:0] p;  // address, first output channel, number of the set
  logic [1:0]       p_last;
  logic             p_step, p_done;
  logic [1:0]       sets;        // how many sets are loaded and still needed: 0, 1 or 2
  logic [1:0]       sets_ready;  // ... and not used yet. The last results of a group may still be on
                                 // their way when the first ones of the next group want to start.

  loop_nest #(.LOOPS(2), .VALUES(3)) param_loops (
      .clk, .start, .step(p_step),
      .count({out_groups, 16'(up_to_16(out_c, p[1]))}),
      .base({16'd0, 16'd0, params}),
      .stride({{16'd1, 16'd0}, {16'd16, 16'd0}, {16'd192, 16'd12}}),
      .value(p), .first(), .last(p_last), .done(p_done)
  );

  logic [3:0]         p_channel, asked_channel;
  logic               asked_set;
  logic [15:0][31:0]  bias[2], mult[2];
  logic [15:0][ 5:0]  shift[2];
  always_ff @(posedge clk) begin
    if (start || (p_step && p_last[0])) p_channel <= '0;
    else if (p_step) p_channel <= p_channel + 1'b1;
    asked_channel <= p_channel;
    asked_set     <= p[2][0];
    if (rsp_valid) begin
      bias[asked_set][asked_channel]  <= rsp_data[31:0];
      mult[asked_set][asked_channel]  <= rsp_data[63:32];
      shift[asked_set][asked_channel] <= rsp_data[69:64];
    end
  end

  // ---- Which totals to read. Loops, from inside: column, row, strip, output channels.
  logic [4:0][15:0] t;  // address of the result, pixel, first row of the strip, first channel, set
  logic [3:0]       t_last;
  logic             t_step, t_done;
  logic [15:0]      rows_left, rows;
  assign rows_left = out_h - t[2];
  assign rows      = rows_left < strip_rows ? rows_left : strip_rows;

  loop_nest #(.LOOPS(4), .VALUES(5)) total_loops (
      .clk, .start, .step(t_step),
      .count({out_groups, strips, rows, out_w}),
      .base({16'd0, 16'd0, 16'd0, 16'd0, dst}),
      .stride({{16'd1, 16'd0, 16'd0, 16'd0},
               {16'd16, 16'd0, 16'd0, 16'd0},
               {16'd0, strip_rows, 16'd0, 16'd0},
               {16'd0, 16'd0, out_w, 16'd1},
               {16'd16, strip_rows * out_row, out_row, out_c}}),
      .value(t), .first(), .last(t_last), .done(t_done)
  );

  // ---- The pipeline: total -> plus bias -> three stages of requantize -> write.
  // Everything moves together, or stands still while the scratchpad is busy.
  logic move, out_valid;
  logic [1:0] strips_ready;  // complete strips that are not read yet
  assign t_step     = move && !t_done && strips_ready != 0 && sets_ready != 0 && !rst;
  assign read       = t_step;
  assign read_pixel = t[1][6:0];

  // Travels next to the numbers: where the result goes, and whether it is the last one of a strip,
  // of a set of parameters, or of the instruction.
  logic [4:0][23:0]  label;
  logic [15:0]       out_address;
  logic [ 4:0]       out_len;
  logic              strip_end, set_end, all_end;
  assign {out_address, out_len, strip_end, set_end, all_end} = label[4];

  logic [1:0]        valid;
  logic              set1;
  logic [15:0][31:0] acc;

  always_ff @(posedge clk) begin
    if (rst || start) valid <= '0;
    else if (move) valid <= {valid[0], t_step};
    if (move) begin
      label <= {label[3:0], t[0], up_to_16(out_c, t[3]), &t_last[1:0], &t_last[2:0], &t_last[3:0]};
      set1  <= t[4][0];
      for (int c = 0; c < 16; c++) acc[c] <= total[c] + bias[set1][c];
    end
  end

  logic set2;
  always_ff @(posedge clk) if (move) set2 <= set1;

  logic [15:0] ready, valids;
  for (genvar c = 0; c < 16; c++) begin : g_channel
    requantize to_int8 (
        .clk, .rst(rst || start),
        .in_valid(valid[1]), .in_ready(ready[c]),
        .acc(acc[c]), .mult(mult[set2][c]), .shift(shift[set2][c]), .lo(clamp_min), .hi(clamp_max),
        .out_valid(valids[c]), .out_ready(req_ready && req_write), .out(req_data[8*c+:8])
    );
  end
  assign move      = &ready;
  assign out_valid = &valids;

  // ---- The port: results first, parameters when there is nothing to write.
  assign req_write = out_valid;
  assign req_valid = out_valid || (!p_done && sets != 2'd2 && !rst);
  assign req_addr  = out_valid ? out_address : p[0];
  assign req_len   = out_valid ? out_len : 5'd12;
  assign p_step    = !out_valid && req_valid && req_ready;

  logic written, set_loaded, set_unused;
  assign written       = out_valid && req_ready;
  assign strip_written = written && strip_end;
  assign set_unused    = written && set_end;
  assign set_loaded    = p_step && p_last[0];
  assign done          = written && all_end;

  always_ff @(posedge clk) begin
    if (rst || start) begin
      sets         <= '0;
      sets_ready   <= '0;
      strips_ready <= '0;
      read_half    <= 1'b0;
    end else begin
      sets         <= sets + 2'(set_loaded) - 2'(set_unused);
      sets_ready   <= sets_ready + 2'(set_loaded) - 2'(t_step && (&t_last[2:0]));
      strips_ready <= strips_ready + 2'(strip_ready) - 2'(t_step && (&t_last[1:0]));
      if (t_step && (&t_last[1:0])) read_half <= !read_half;
    end
  end
endmodule
