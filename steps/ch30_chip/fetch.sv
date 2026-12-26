// Reads the instructions of the program from the DRAM, a few of them in advance.
module fetch #(
    parameter int AHEAD = 4  // so many instructions are on the way or waiting here; a power of two
) (
    input  logic              clk,
    input  logic              rst,
    input  logic              start,
    input  logic [31:0]       program_address,
    input  logic [15:0]       count,
    // AXI4, only reading. Every instruction is one burst with 8 beats.
    output logic              ar_valid,
    input  logic              ar_ready,
    output logic [31:0]       ar_addr,
    input  logic              r_valid,
    output logic              r_ready,
    input  logic [63:0]       r_data,
    // The instructions, in the order of the program
    output logic              out_valid,
    input  logic              out_ready,
    output logic [15:0][31:0] out
);
  logic [15:0]              left;    // not asked for yet
  logic [$clog2(AHEAD):0]   places;  // free places for whole instructions
  logic                     ask, take;
  assign ar_valid = left != 0 && places != 0;
  assign ask      = ar_valid && ar_ready;
  assign take     = out_valid && out_ready;

  always_ff @(posedge clk) begin
    if (rst) begin
      left   <= '0;
      places <= ($clog2(AHEAD) + 1)'(AHEAD);
    end else begin
      if (start) left <= count;
      else if (ask) left <= left - 16'd1;
      places <= places - ($clog2(AHEAD) + 1)'(ask) + ($clog2(AHEAD) + 1)'(take);
    end
    if (start) ar_addr <= program_address;
    else if (ask) ar_addr <= ar_addr + 32'd64;
  end

  // There is room for everything that was asked for, so the bus never has to wait for us.
  logic        word_valid, word_ready;
  logic [63:0] word;
  stream_fifo #(.WIDTH(64), .DEPTH(8 * AHEAD)) arrived (
      .clk, .rst, .in_valid(r_valid), .in_ready(r_ready), .in_data(r_data),
      .out_valid(word_valid), .out_ready(word_ready), .out_data(word)
  );

  // Put 8 words together.
  logic [3:0]       have;
  logic [7:0][63:0] words;
  assign out_valid  = have == 4'd8;
  assign out        = words;
  assign word_ready = !out_valid;
  always_ff @(posedge clk) begin
    if (rst) have <= '0;
    else if (take) have <= '0;
    else if (word_valid && word_ready) have <= have + 4'd1;
    if (word_valid && word_ready) words[have[2:0]] <= word;
  end
endmodule
