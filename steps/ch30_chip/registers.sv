// How the CPU talks to the chip: a few registers behind AXI4-Lite, the small sibling of AXI4
// (32 bits, one word at a time, no bursts).
//
//   0x00 START     write 1: run the program
//   0x04 STATUS    bit 0: running, bit 1: finished, bit 2: the DRAM reported an error
//   0x08 PROGRAM   address of the first instruction in the DRAM, a multiple of 64
//   0x0C COUNT     number of instructions
//   0x10 POSITION  tokens in the KV cache (chapter 20)
//   0x14 CYCLES    since the start
//   0x18 BUSY      cycles in which the DMA (0x18), the MXU (0x1C), the VPU (0x20) were working
module registers (
    input  logic             clk,
    input  logic             rst,
    // AXI4-Lite
    input  logic             aw_valid,
    output logic             aw_ready,
    input  logic [ 5:0]      aw_addr,
    input  logic             w_valid,
    output logic             w_ready,
    input  logic [31:0]      w_data,
    output logic             b_valid,
    input  logic             b_ready,
    input  logic             ar_valid,
    output logic             ar_ready,
    input  logic [ 5:0]      ar_addr,
    output logic             r_valid,
    input  logic             r_ready,
    output logic [31:0]      r_data,
    // To and from the chip
    output logic             start,      // 1 for one cycle
    output logic [31:0]      program_address,
    output logic [15:0]      count,
    output logic [15:0]      position,
    input  logic             finished,   // 1 for one cycle
    input  logic             error,
    input  logic [2:0]       busy
);
  logic       running, complete;
  logic [3:0][31:0] cycles;  // all, DMA, MXU, VPU

  // A write happens when the address and the data are both there and the last answer was taken.
  logic write;
  assign write    = aw_valid && w_valid && !b_valid;
  assign aw_ready = write;
  assign w_ready  = write;

  logic read;
  assign read     = ar_valid && !r_valid;
  assign ar_ready = read;

  always_ff @(posedge clk) begin
    if (rst) begin
      b_valid  <= 1'b0;
      r_valid  <= 1'b0;
      start    <= 1'b0;
      running  <= 1'b0;
      complete <= 1'b0;
    end else begin
      b_valid <= write || (b_valid && !b_ready);
      r_valid <= read || (r_valid && !r_ready);
      start   <= write && aw_addr == 6'h00 && w_data[0] && !running;
      if (start) {running, complete} <= 2'b10;
      else if (finished) {running, complete} <= 2'b01;
    end

    if (write) begin
      case (aw_addr)
        6'h08:   program_address <= w_data;
        6'h0C:   count <= w_data[15:0];
        6'h10:   position <= w_data[15:0];
        default: ;
      endcase
    end
    if (read) begin
      case (ar_addr)
        6'h04:   r_data <= {29'd0, error, complete, running};
        6'h08:   r_data <= program_address;
        6'h0C:   r_data <= {16'd0, count};
        6'h10:   r_data <= {16'd0, position};
        6'h14:   r_data <= cycles[0];
        6'h18:   r_data <= cycles[1];
        6'h1C:   r_data <= cycles[2];
        6'h20:   r_data <= cycles[3];
        default: r_data <= '0;
      endcase
    end

    if (start) cycles <= '0;
    else if (running) begin
      cycles[0] <= cycles[0] + 32'd1;
      for (int e = 0; e < 3; e++) cycles[e+1] <= cycles[e+1] + 32'(busy[e]);
    end
  end
endmodule
