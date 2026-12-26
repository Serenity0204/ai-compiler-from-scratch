// Turns a 32-bit sum into an int8 number: clamp(round(acc * mult / 2^shift), lo, hi).
// The same result as requantize() and clamp_i8() in ch05_quantize/quant_math.h, bit by bit.
//
// A pipeline with three stages: a result comes out 3 cycles after its input,
// but a new input is accepted in every cycle.
module requantize (
    input  logic               clk,
    input  logic               rst,
    input  logic               in_valid,
    output logic               in_ready,
    input  logic signed [31:0] acc,
    input  logic signed [31:0] mult,
    input  logic        [ 5:0] shift,  // 1 .. 62
    input  logic signed [ 7:0] lo,
    input  logic signed [ 7:0] hi,
    output logic               out_valid,
    input  logic               out_ready,
    output logic signed [ 7:0] out
);
  // All stages move together. They stop if a finished result is waiting and nobody takes it.
  logic move;
  assign move     = out_ready || !out_valid;
  assign in_ready = move;

  // Stage 1: multiply. 32 x 32 bits give 64 bits.
  logic               valid1;
  logic signed [63:0] product;
  logic        [ 5:0] shift1;
  logic signed [ 7:0] lo1, hi1;

  // Stage 2: add one half, so that cutting off the fraction becomes rounding.
  logic               valid2;
  logic signed [63:0] rounded;
  logic        [ 5:0] shift2;
  logic signed [ 7:0] lo2, hi2;

  // Stage 3: shift right, then clamp.
  logic signed [63:0] shifted;
  assign shifted = rounded >>> shift2;  // >>> keeps the sign

  always_ff @(posedge clk) begin
    if (rst) begin
      valid1    <= 1'b0;
      valid2    <= 1'b0;
      out_valid <= 1'b0;
    end else if (move) begin
      valid1    <= in_valid;
      valid2    <= valid1;
      out_valid <= valid2;
    end

    if (move) begin
      product <= acc * mult;
      {shift1, lo1, hi1} <= {shift, lo, hi};

      rounded <= product + (64'sd1 <<< (shift1 - 6'd1));
      {shift2, lo2, hi2} <= {shift1, lo1, hi1};

      if (shifted < 64'(lo2)) out <= lo2;
      else if (shifted > 64'(hi2)) out <= hi2;
      else out <= shifted[7:0];
    end
  end
endmodule
