// Repeats its input CYCLES clock cycles later: a chain of registers.
module delay #(
    parameter int WIDTH  = 8,
    parameter int CYCLES = 1
) (
    // verilator lint_off UNUSEDSIGNAL
    input  logic             clk,  // not used if CYCLES is 0: then this is only a wire
    input  logic             rst,
    // verilator lint_on UNUSEDSIGNAL
    input  logic [WIDTH-1:0] in,
    output logic [WIDTH-1:0] out
);
  if (CYCLES == 0) begin : g_wire
    assign out = in;
  end else begin : g_chain
    logic [CYCLES*WIDTH-1:0] stages;  // the newest word is on the right
    assign out = stages[CYCLES*WIDTH-1-:WIDTH];
    always_ff @(posedge clk) begin
      if (rst) stages <= '0;
      else stages <= (CYCLES * WIDTH)'({stages, in});  // the oldest word drops out on the left
    end
  end
endmodule
