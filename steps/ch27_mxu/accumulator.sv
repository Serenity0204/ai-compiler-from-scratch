// Adds up the partial sums that leave the systolic array: total[pixel] += sum.
//
// Two halves with 128 pixels each: while one half is being filled, the other one can be read.
module accumulator #(
    parameter int COLS     = 16,
    parameter int SUM_BITS = 20
) (
    input  logic                           clk,
    input  logic                           rst,
    // Sums from the array.
    input  logic                           in_valid,
    input  logic                           in_first,  // the first sum of this pixel: do not add the old total
    input  logic                           in_half,
    input  logic [         6:0]            in_pixel,
    input  logic [COLS-1:0][SUM_BITS-1:0]  in_sum,
    // Totals for the output. They appear one cycle after `read`.
    input  logic                           read,
    input  logic                           read_half,
    input  logic [         6:0]            read_pixel,
    output logic [COLS-1:0][        31:0]  total
);
  // Cycle 1: read the old total. Cycle 2: add and write back.
  logic                          valid, first, half;
  logic [         6:0]           pixel;
  logic [COLS-1:0][SUM_BITS-1:0] sum;
  logic [COLS-1:0][        31:0] old, new_total;

  always_ff @(posedge clk) begin
    valid <= in_valid && !rst;
    first <= in_first;
    half  <= in_half;
    pixel <= in_pixel;
    sum   <= in_sum;
  end

  logic [1:0][COLS*32-1:0] out;
  assign old = out[half];

  for (genvar c = 0; c < COLS; c++) begin : g_add
    assign new_total[c] = (first ? 32'd0 : old[c]) + 32'(signed'(sum[c]));
  end

  for (genvar h = 0; h < 2; h++) begin : g_half
    logic adding;  // this half belongs to the array now, not to the reader
    assign adding = in_valid && in_half == 1'(h);
    sram_two_ports #(.WORDS(128), .BYTES(COLS * 4)) memory (
        .clk,
        .read(adding || (read && read_half == 1'(h))),
        .read_address(adding ? in_pixel : read_pixel),
        .out(out[h]),
        .write(valid && half == 1'(h)),
        .write_address(pixel),
        .in(new_total)
    );
  end

  logic shown;  // which half was read last
  always_ff @(posedge clk) if (read) shown <= read_half;
  assign total = out[shown];

`ifndef SYNTHESIS
  // If the same pixel came twice in a row, the second one would read the total before the first one
  // is written. That cannot happen: new weights need at least one cycle in between. Watch out anyway.
  always_ff @(posedge clk) begin
    if (valid && in_valid && !in_first && !rst) assert (half != in_half || pixel != in_pixel);
  end
`endif
endmodule
