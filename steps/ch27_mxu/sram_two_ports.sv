// On-chip memory with two doors: one word is read and one word is written in the same cycle.
// If both have the same address, the read still gets the old word.
module sram_two_ports #(
    parameter int WORDS = 128,
    parameter int BYTES = 64  // per word
) (
    input  logic                     clk,
    input  logic                     read,
    input  logic [$clog2(WORDS)-1:0] read_address,
    output logic [      8*BYTES-1:0] out,           // one cycle later, stays until the next read
    input  logic                     write,
    input  logic [$clog2(WORDS)-1:0] write_address,
    input  logic [      8*BYTES-1:0] in
);
  logic [8*BYTES-1:0] cells[WORDS];

  always_ff @(posedge clk) begin
    if (read) out <= cells[read_address];
    if (write) cells[write_address] <= in;
  end
endmodule
