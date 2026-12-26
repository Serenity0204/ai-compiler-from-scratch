// A weight-stationary systolic array: out[c] = sum over r of x[r] * weight[r][c].
//
// The outside sees straight vectors: all of x goes in together, all of out comes out together,
// ROWS + COLS - 1 cycles later. The diagonal waves inside are made by the delays at the edges.
module systolic_array #(
    parameter int ROWS     = 16,  // numbers in x: input channels
    parameter int COLS     = 16,  // numbers in out: output channels
    parameter int SUM_BITS = 20   // enough for 16 products of two int8 numbers
) (
    input  logic                                  clk,
    input  logic                                  rst,
    // One vector per cycle. `in_take`: this vector and all later ones use the new weights.
    input  logic                                  in_valid,
    input  logic                                  in_take,
    input  logic        [ROWS-1:0][         7:0]  in_x,
    // New weights, one column per cycle, also while vectors are going in.
    input  logic                                  load_valid,
    input  logic        [$clog2(COLS)-1:0]        load_col,
    input  logic        [ROWS-1:0][         7:0]  load_w,
    output logic                                  out_valid,
    output logic        [COLS-1:0][SUM_BITS-1:0]  out_sum
);
  localparam int STEP_BITS = $clog2(COLS);
  localparam int EDGE_BITS = 8 + 1 + 1 + STEP_BITS + 8;  // everything that enters a row

  // The wires between the PEs. h_*[r][c] enters PE (r, c) from the left, v_sum[r][c] from above.
  logic [ROWS-1:0][COLS:0][          7:0] h_x;
  logic [ROWS-1:0][COLS:0]                h_take;
  logic [ROWS-1:0][COLS:0]                h_valid;
  logic [ROWS-1:0][COLS:0][STEP_BITS-1:0] h_steps;
  logic [ROWS-1:0][COLS:0][          7:0] h_w;
  logic [ROWS:0][COLS-1:0][ SUM_BITS-1:0] v_sum;

  assign v_sum[0] = '0;

  for (genvar r = 0; r < ROWS; r++) begin : g_row
    // Row r starts r cycles later than row 0.
    delay #(.WIDTH(EDGE_BITS), .CYCLES(r)) skew (
        .clk, .rst,
        .in ({in_x[r], in_take && in_valid, load_valid, load_col, load_w[r]}),
        .out({h_x[r][0], h_take[r][0], h_valid[r][0], h_steps[r][0], h_w[r][0]})
    );
    for (genvar c = 0; c < COLS; c++) begin : g_col
      pe #(.SUM_BITS(SUM_BITS), .STEP_BITS(STEP_BITS)) cell_i (
          .clk, .rst,
          .x_in(h_x[r][c]),           .x_out(h_x[r][c+1]),
          .take_in(h_take[r][c]),     .take_out(h_take[r][c+1]),
          .w_valid_in(h_valid[r][c]), .w_valid_out(h_valid[r][c+1]),
          .w_steps_in(h_steps[r][c]), .w_steps_out(h_steps[r][c+1]),
          .w_in(h_w[r][c]),           .w_out(h_w[r][c+1]),
          .sum_in(v_sum[r][c]),       .sum_out(v_sum[r+1][c])
      );
    end
  end

  // Column c finishes c cycles later than column 0: the early columns wait for the last one.
  for (genvar c = 0; c < COLS; c++) begin : g_out
    delay #(.WIDTH(SUM_BITS), .CYCLES(COLS - 1 - c)) unskew (
        .clk, .rst, .in(v_sum[ROWS][c]), .out(out_sum[c])
    );
  end

  delay #(.WIDTH(1), .CYCLES(ROWS + COLS - 1)) valid_delay (
      .clk, .rst, .in(in_valid), .out(out_valid)
  );
endmodule
