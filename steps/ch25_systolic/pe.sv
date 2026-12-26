// Processing element: one multiplier, one adder, and two weights.
//
//                 sum_in
//                   |
//   x_in, w_in --> [PE] --> x_out, w_out      one cycle later
//                   |
//                 sum_out = sum_in + x_in * weight
module pe #(
    parameter int SUM_BITS = 20,
    parameter int STEP_BITS = 4
) (
    input  logic                       clk,
    input  logic                       rst,
    // From the left neighbor.
    input  logic signed [         7:0] x_in,
    input  logic                       take_in,     // from this x on, use the waiting weight
    input  logic                       w_valid_in,  // a new weight is passing by
    input  logic        [STEP_BITS-1:0] w_steps_in,  // how many PEs it still has to go
    input  logic signed [         7:0] w_in,
    // To the right neighbor.
    output logic signed [         7:0] x_out,
    output logic                       take_out,
    output logic                       w_valid_out,
    output logic        [STEP_BITS-1:0] w_steps_out,
    output logic signed [         7:0] w_out,
    // From top to bottom.
    input  logic signed [SUM_BITS-1:0] sum_in,
    output logic signed [SUM_BITS-1:0] sum_out
);
  logic signed [7:0] waiting;  // the next weight arrives here while the PE is still busy
  logic signed [7:0] working;  // the weight in use
  logic signed [7:0] weight;
  assign weight = take_in ? waiting : working;

  logic home;  // this weight has reached its place
  assign home = w_valid_in && w_steps_in == 0;

  logic signed [15:0] product;
  assign product = x_in * weight;

  always_ff @(posedge clk) begin
    x_out       <= x_in;
    w_out       <= w_in;
    w_steps_out <= w_steps_in - 1'b1;
    take_out    <= take_in && !rst;
    w_valid_out <= w_valid_in && !home && !rst;

    if (home) waiting <= w_in;
    working <= weight;
    sum_out <= sum_in + SUM_BITS'(product);
  end
endmodule
