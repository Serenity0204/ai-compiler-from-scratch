// The DMA: moves data between the DRAM and the scratchpad. It talks to the DRAM over AXI4.
//
//   load:   ar (addresses) -->  DRAM  --> r (data) --> scratchpad
//   store:  aw (addresses) -->  DRAM  <-- w (data) <-- scratchpad,   then b: "it is written"
module dma (
    input  logic              clk,
    input  logic              rst,
    // One instruction, see instruction.h. `done` is 1 for one cycle when everything has arrived.
    input  logic              in_valid,
    output logic              in_ready,
    input  logic [15:0][31:0] in,
    output logic              done,
    output logic              error,      // the DRAM refused something; stays 1 until the next reset
    // One port of the scratchpad.
    output logic              req_valid,
    input  logic              req_ready,
    output logic              req_write,
    output logic [ 15:0]      req_addr,
    output logic [  4:0]      req_len,
    output logic [127:0]      req_data,
    input  logic              rsp_valid,
    input  logic [127:0]      rsp_data,
    // AXI4: read address, read data, write address, write data, write response.
    output logic              ar_valid,
    input  logic              ar_ready,
    output logic [31:0]       ar_addr,
    output logic [ 7:0]       ar_len,     // number of beats - 1
    input  logic              r_valid,
    output logic              r_ready,
    input  logic [63:0]       r_data,
    input  logic [ 1:0]       r_resp,     // 0 = fine
    input  logic              r_last,
    output logic              aw_valid,
    input  logic              aw_ready,
    output logic [31:0]       aw_addr,
    output logic [ 7:0]       aw_len,
    output logic              w_valid,
    input  logic              w_ready,
    output logic [63:0]       w_data,
    output logic [ 7:0]       w_strb,     // which of the 8 bytes to write
    output logic              w_last,
    input  logic              b_valid,
    output logic              b_ready,
    input  logic [ 1:0]       b_resp
);
  localparam int BURST = 2048;  // at most 256 beats, and never across a multiple of 4096: both rules of AXI

  // ---- Take an instruction, multiply, start.
  logic [15:0][31:0] instr;
  logic              busy, store, start, running;
  logic [1:0]        prepare;
  assign in_ready = !busy;
  assign store    = instr[0][0];  // DmaLoad = 0, DmaStore = 1
  assign start    = prepare == 2'd1;

  always_ff @(posedge clk) begin
    if (rst) begin
      busy    <= 1'b0;
      running <= 1'b0;
      prepare <= '0;
    end else begin
      if (in_valid && in_ready) begin
        busy    <= 1'b1;
        prepare <= 2'd2;
      end else if (prepare != 0) prepare <= prepare - 2'd1;
      if (start) running <= 1'b1;
      if (done) {running, busy} <= '0;
    end
    if (in_valid && in_ready) instr <= in;
  end

  logic [31:0] dram, stride;
  logic [15:0] rows, row_bytes, all_bytes;
  assign dram              = instr[12];
  assign stride            = instr[13];
  assign {row_bytes, rows} = instr[14];
  always_ff @(posedge clk) all_bytes <= rows * row_bytes;

  // Pieces without a gap between them are one large piece.
  logic        together;
  logic [15:0] bytes, pieces;
  assign together = stride == 32'(row_bytes);
  assign bytes    = together ? all_bytes : row_bytes;
  assign pieces   = together ? 16'd1 : rows;

  // ---- The addresses: one burst after the other, without waiting for the data.
  logic [31:0] burst_address;
  logic [11:0] burst_length;
  logic        burst_step, burst_done;
  cutter #(.LIMIT(BURST)) bursts (
      .clk, .start, .step(burst_step), .first_address(dram), .stride, .bytes, .pieces,
      .address(burst_address), .length(burst_length), .piece_end(), .done(burst_done)
  );
  logic [11:0] last_byte;  // counted from the beginning of the first beat
  assign last_byte  = 12'(burst_address[2:0]) + burst_length - 12'd1;
  assign burst_step = (ar_valid && ar_ready) || (aw_valid && aw_ready);

  assign ar_valid = running && !store && !burst_done;
  assign aw_valid = running && store && !burst_done;
  assign ar_addr  = {burst_address[31:3], 3'b000};
  assign aw_addr  = ar_addr;
  assign ar_len   = last_byte[10:3];
  assign aw_len   = ar_len;

  // ---- The data: one beat after the other. One request to the scratchpad for each.
  logic [31:0] beat_address;
  logic [ 3:0] beat_length;
  logic        beat_step, beat_piece_end, beat_done;
  cutter #(.LIMIT(8)) beats (
      .clk, .start, .step(beat_step), .first_address(dram), .stride, .bytes, .pieces,
      .address(beat_address), .length(beat_length), .piece_end(beat_piece_end), .done(beat_done)
  );
  logic [2:0] offset;  // the first useful byte of the beat
  assign offset    = beat_address[2:0];
  assign beat_step = req_valid && req_ready;

  logic [15:0] spm_address;
  always_ff @(posedge clk) begin
    if (start) spm_address <= store ? instr[3][15:0] : instr[4][31:16];
    else if (beat_step) spm_address <= spm_address + 16'(beat_length);
  end

  // ---- Load: r --> queue --> scratchpad
  logic        got_valid;
  logic [63:0] got_data;
  stream_fifo #(.WIDTH(64)) arrived (
      .clk, .rst, .in_valid(r_valid), .in_ready(r_ready), .in_data(r_data),
      .out_valid(got_valid), .out_ready(!store && beat_step), .out_data(got_data)
  );

  // ---- Store: scratchpad --> queue --> w
  // The scratchpad cannot wait with its answer. So only ask when there is a free place in the queue.
  localparam int PLACES = 4;
  logic [2:0] places;
  logic [2:0] asked_offset;
  logic [3:0] asked_length;
  logic       asked_last, burst_ends;
  assign burst_ends = beat_piece_end || (&beat_address[10:3]);
  always_ff @(posedge clk) begin
    asked_offset <= offset;
    asked_length <= beat_length;
    asked_last   <= burst_ends;
    if (rst) places <= 3'(PLACES);
    else places <= places - 3'(store && beat_step) + 3'(w_valid && w_ready);
  end

  logic [7:0] strobes;
  assign strobes = 8'((9'd1 << asked_length) - 9'd1) << asked_offset;
  stream_fifo #(.WIDTH(73), .DEPTH(PLACES)) leaving (
      .clk, .rst, .in_valid(rsp_valid), .in_ready(),
      .in_data({asked_last, strobes, rsp_data[63:0] << {asked_offset, 3'b000}}),
      .out_valid(w_valid), .out_ready(w_ready), .out_data({w_last, w_strb, w_data})
  );

  assign req_valid = running && !beat_done && !rst && (store ? places != 0 : got_valid);
  assign req_write = !store;
  assign req_addr  = spm_address;
  assign req_len   = 5'(beat_length);
  assign req_data  = {64'd0, got_data >> {offset, 3'b000}};

  // ---- Finished? A load: when the last beat is in the scratchpad. A store: when the DRAM has
  // confirmed every burst.
  logic [15:0] unconfirmed;
  assign b_ready = 1'b1;
  always_ff @(posedge clk) begin
    if (rst) unconfirmed <= '0;
    else unconfirmed <= unconfirmed + 16'(aw_valid && aw_ready) - 16'(b_valid && b_ready);
  end
  assign done = running && burst_done && beat_done && (!store || (places == 3'(PLACES) && unconfirmed == 0));

  always_ff @(posedge clk) begin
    if (rst) error <= 1'b0;
    else if ((r_valid && r_ready && r_resp != 0) || (b_valid && b_resp != 0)) error <= 1'b1;
  end

`ifndef SYNTHESIS
  axi_rules #(.WIDTH(40)) ar_rules (.clk, .rst, .valid(ar_valid), .ready(ar_ready), .data({ar_len, ar_addr}));
  axi_rules #(.WIDTH(40)) aw_rules (.clk, .rst, .valid(aw_valid), .ready(aw_ready), .data({aw_len, aw_addr}));
  axi_rules #(.WIDTH(73)) w_rules (.clk, .rst, .valid(w_valid), .ready(w_ready), .data({w_last, w_strb, w_data}));
  assert property (@(posedge clk) disable iff (rst) ar_valid |-> ar_addr[11:0] + {1'b0, ar_len, 3'b000} >= ar_addr[11:0]);
  assert property (@(posedge clk) disable iff (rst) aw_valid |-> aw_addr[11:0] + {1'b0, aw_len, 3'b000} >= aw_addr[11:0]);
`endif
endmodule
