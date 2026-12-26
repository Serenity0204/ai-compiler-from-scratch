// Nested for-loops as a circuit. Every `step` moves to the next iteration, one per cycle.
//
//   for (i2 = 0; i2 < count[2]; i2++)
//     for (i1 = 0; i1 < count[1]; i1++)
//       for (i0 = 0; i0 < count[0]; i0++)
//         value[v] = base[v] + i2 * stride[v][2] + i1 * stride[v][1] + i0 * stride[v][0];
//
// Only additions are needed: every loop remembers the value with which it began its current
// iteration. All numbers have 16 bits and wrap around, so negative strides work too.
module loop_nest #(
    parameter int LOOPS  = 3,  // loop 0 is the innermost one
    parameter int VALUES = 1
) (
    input  logic                                     clk,
    input  logic                                     start,   // begin with the first iteration
    input  logic                                     step,
    input  logic [ LOOPS-1:0][15:0]                  count,   // at least 1
    input  logic [VALUES-1:0][15:0]                  base,
    input  logic [VALUES-1:0][LOOPS-1:0][15:0]       stride,
    output logic [VALUES-1:0][15:0]                  value,
    output logic [ LOOPS-1:0]                        first,   // loop l is in its first iteration
    output logic [ LOOPS-1:0]                        last,    // ... in its last one
    output logic                                     done     // `step` was given in the last iteration of all
);
  logic [LOOPS-1:0][15:0] index;

  // The loop that goes on is the innermost one that is not at its end. The loops inside it start again.
  logic [LOOPS-1:0] next, again;
  always_comb begin
    logic inside_ended;
    inside_ended = 1'b1;
    for (int l = 0; l < LOOPS; l++) begin
      next[l]      = inside_ended && !last[l];
      inside_ended = inside_ended && last[l];
      again[l]     = inside_ended;
    end
  end

  for (genvar l = 0; l < LOOPS; l++) begin : g_loop
    assign first[l] = index[l] == 16'd0;
    assign last[l]  = index[l] == count[l] - 16'd1;
    always_ff @(posedge clk) begin
      if (start) index[l] <= 16'd0;
      else if (step && next[l]) index[l] <= index[l] + 16'd1;
      else if (step && again[l]) index[l] <= 16'd0;
    end
  end

  always_ff @(posedge clk) begin
    if (start) done <= 1'b0;
    else if (step && (&last)) done <= 1'b1;
  end

  for (genvar v = 0; v < VALUES; v++) begin : g_value
    logic [LOOPS*16-1:0] began;  // for every loop: the value at the beginning of its current iteration
    logic [        15:0] old, add, moved;
    always_comb begin
      old = '0;
      add = '0;
      for (int l = 0; l < LOOPS; l++) begin
        if (next[l]) begin
          old = began[16*l+:16];
          add = stride[v][l];
        end
      end
      moved = old + add;
    end
    for (genvar l = 0; l < LOOPS; l++) begin : g_began
      always_ff @(posedge clk) begin
        if (start) began[16*l+:16] <= base[v];
        else if (step && (|next[LOOPS-1:l])) began[16*l+:16] <= moved;
      end
    end
    assign value[v] = began[15:0];
  end
endmodule
