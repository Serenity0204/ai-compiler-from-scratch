// Watches one channel during the simulation: whoever has said "valid" must wait for "ready"
// without changing anything. This module contains no circuit.
module axi_rules #(
    parameter int WIDTH = 8
) (
    input logic             clk,
    input logic             rst,
    input logic             valid,
    input logic             ready,
    input logic [WIDTH-1:0] data
);
`ifndef SYNTHESIS
  assert property (@(posedge clk) disable iff (rst) valid && !ready |=> valid);
  assert property (@(posedge clk) disable iff (rst) valid && !ready |=> $stable(data));
`endif
endmodule
