// Decides who may use which bank in this cycle.
//
// Every port says which banks it needs, and gets all of them or nothing. The ports are asked one
// after the other. Who is asked first changes in every cycle, so everybody is first at least once
// in PORTS cycles, and the first one always wins.
module arbiter #(
    parameter int PORTS = 7,
    parameter int BANKS = 4,
    parameter bit TURNS = 1  // 0: port 0 is always first (to see what goes wrong)
) (
    input  logic                         clk,
    input  logic                         rst,
    input  logic [PORTS-1:0]             want,
    input  logic [PORTS-1:0][BANKS-1:0]  need,
    output logic [PORTS-1:0]             grant
);
  localparam int BITS = $clog2(PORTS);
  logic [BITS-1:0] first;

  always_ff @(posedge clk) begin
    if (rst || !TURNS || first == BITS'(PORTS - 1)) first <= '0;
    else first <= first + 1'b1;
  end

  always_comb begin
    logic [BANKS-1:0] busy;
    busy  = '0;
    grant = '0;
    // Two rounds: first, first+1, ... up to the end, then from port 0 up to first-1.
    for (int round = 0; round < 2; round++) begin
      for (int p = 0; p < PORTS; p++) begin
        if ((round == 0) == (BITS'(p) >= first) && want[p] && (need[p] & busy) == '0) begin
          grant[p] = 1'b1;
          busy |= need[p];
        end
      end
    end
  end
endmodule
