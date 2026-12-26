// One of the 16 lanes of the vector unit: clamp(round((a * mult_a + b * mult_b) / 2^shift), lo, hi).
//
// A result comes out 3 cycles after its input. Everything stands still while `move` is 0.
module vpu_lane (
    input  logic               clk,
    input  logic               move,
    input  logic signed [15:0] a,       // int8, or the sum of a pooling window
    input  logic signed [ 7:0] b,
    input  logic signed [31:0] mult_a,
    input  logic signed [31:0] mult_b,
    input  logic        [ 5:0] shift,   // 1 .. 62
    input  logic signed [ 7:0] lo,      // lo and hi do not change while the lane is working
    input  logic signed [ 7:0] hi,
    output logic signed [ 7:0] out
);
  logic signed [47:0] product_a;
  logic signed [39:0] product_b;
  logic signed [63:0] rounded, shifted;
  logic        [ 5:0] shift1, shift2;
  assign shifted = rounded >>> shift2;

  always_ff @(posedge clk) begin
    if (move) begin
      product_a <= a * mult_a;
      product_b <= b * mult_b;
      shift1    <= shift;

      rounded <= 64'(product_a) + 64'(product_b) + (64'sd1 <<< (shift1 - 6'd1));
      shift2  <= shift1;

      if (shifted < 64'(lo)) out <= lo;
      else if (shifted > 64'(hi)) out <= hi;
      else out <= shifted[7:0];
    end
  end
endmodule
