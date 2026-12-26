// The smallest circuit with a memory: it counts the cycles in which `enable` is 1.
module counter (
    input  logic       clk,
    input  logic       rst,
    input  logic       enable,
    output logic [3:0] count
);
  logic [3:0] next;
  assign next = count + 4'd1;  // always calculated, even if nobody needs it

  always_ff @(posedge clk) begin
    if (rst) count <= 4'd0;
    else if (enable) count <= next;
  end
endmodule
