// A queue between a sender and a receiver that work at different speeds.
// A word moves only in a cycle in which valid and ready are both 1.
module stream_fifo #(
    parameter int WIDTH = 8,
    parameter int DEPTH = 2  // a power of two
) (
    input  logic             clk,
    input  logic             rst,
    input  logic             in_valid,
    output logic             in_ready,
    input  logic [WIDTH-1:0] in_data,
    output logic             out_valid,
    input  logic             out_ready,
    output logic [WIDTH-1:0] out_data
);
  localparam int BITS = $clog2(DEPTH);

  logic [WIDTH-1:0] slots[DEPTH];
  logic [BITS-1:0]  first, last;  // where to read and where to write next; they wrap around
  logic [BITS:0]    used;         // one more bit: `used` may be equal to DEPTH

  assign in_ready  = used != (BITS + 1)'(DEPTH);
  assign out_valid = used != 0;
  assign out_data  = slots[first];

  logic put, take;
  assign put  = in_valid && in_ready;
  assign take = out_valid && out_ready;

  always_ff @(posedge clk) begin
    if (put) slots[last] <= in_data;
    if (rst) begin
      first <= '0;
      last  <= '0;
      used  <= '0;
    end else begin
      if (put) last <= last + 1'b1;
      if (take) first <= first + 1'b1;
      if (put && !take) used <= used + 1'b1;
      if (take && !put) used <= used - 1'b1;
    end
  end
endmodule
