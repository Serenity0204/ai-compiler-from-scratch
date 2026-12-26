// A block of on-chip memory with one door: one read or one write per cycle.
// The word that is read appears one cycle later and stays until the next read.
//
// A chip factory delivers such blocks ready-made; they are ten times denser than registers.
// So synthesis leaves this module alone, and this file only describes how it behaves.
module sram #(
    parameter int WORDS = 512,
    parameter int BYTES = 16  // per word
) (
    input  logic                     clk,
    input  logic                     enable,
    input  logic                     write,
    input  logic [$clog2(WORDS)-1:0] address,
    input  logic [        BYTES-1:0] mask,     // which bytes to write
    input  logic [      8*BYTES-1:0] in,
    output logic [      8*BYTES-1:0] out
);
  logic [8*BYTES-1:0] cells[WORDS];

  always_ff @(posedge clk) begin
    if (enable && !write) out <= cells[address];
    if (enable && write) begin
      for (int b = 0; b < BYTES; b++) begin
        if (mask[b]) cells[address][8*b+:8] <= in[8*b+:8];
      end
    end
  end
endmodule
