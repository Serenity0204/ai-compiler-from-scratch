// Two registers that exchange their contents in every cycle, without a temporary variable.
module swap (
    input  logic       clk,
    input  logic       rst,
    output logic [7:0] a,
    output logic [7:0] b
);
  always_ff @(posedge clk) begin
    if (rst) begin
      a <= 8'd3;
      b <= 8'd7;
    end else begin
      a <= b;  // both lines read the OLD values, then all registers change together
      b <= a;
    end
  end
endmodule
