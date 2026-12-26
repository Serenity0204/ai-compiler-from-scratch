// Walks over the pieces of a transfer and cuts them where the address reaches a multiple of LIMIT.
//
//   LIMIT = 8:    one part per word on the bus
//   LIMIT = 2048: one part per burst
module cutter #(
    parameter int LIMIT = 8  // a power of two
) (
    input  logic                       clk,
    input  logic                       start,
    input  logic                       step,       // go to the next part
    input  logic [31:0]                first_address,
    input  logic [31:0]                stride,     // from the start of one piece to the next one
    input  logic [15:0]                bytes,      // of one piece
    input  logic [15:0]                pieces,
    output logic [31:0]                address,    // of this part
    output logic [$clog2(LIMIT):0]     length,     // 1 to LIMIT bytes
    output logic                       piece_end,  // the last part of its piece
    output logic                       done        // there are no more parts
);
  localparam int BITS = $clog2(LIMIT);

  logic [31:0] next_piece;
  logic [15:0] bytes_left, pieces_left;

  logic [BITS:0] room;  // up to the next multiple of LIMIT
  assign room      = (BITS + 1)'(LIMIT) - {1'b0, address[BITS-1:0]};
  assign piece_end = bytes_left <= 16'(room);
  assign length    = piece_end ? bytes_left[BITS:0] : room;
  assign done      = pieces_left == 0;

  always_ff @(posedge clk) begin
    if (start) begin
      address     <= first_address;
      next_piece  <= first_address + stride;
      bytes_left  <= bytes;
      pieces_left <= pieces;
    end else if (step && piece_end) begin
      address     <= next_piece;
      next_piece  <= next_piece + stride;
      bytes_left  <= bytes;
      pieces_left <= pieces_left - 16'd1;
    end else if (step) begin
      address    <= address + 32'(length);
      bytes_left <= bytes_left - 16'(length);
    end
  end
endmodule
