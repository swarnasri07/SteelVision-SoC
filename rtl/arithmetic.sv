module mac8 (
    input  wire signed [7:0]  sample,
    input  wire signed [7:0]  weight,
    input  wire signed [31:0] accumulator,
    output wire signed [31:0] next_accumulator
);
    wire signed [15:0] product = sample * weight;
    assign next_accumulator = accumulator + {{16{product[15]}}, product};
endmodule

module relu_requant (
    input  wire signed [31:0] accumulator,
    input  wire [4:0] shift,
    output wire [7:0] activation
);
    wire [32:0] positive = accumulator[31] ? 33'd0 : {1'b0, accumulator};
    wire [32:0] half_lsb = shift == 0 ? 33'd0 : (33'd1 << (shift - 1'b1));
    wire [32:0] rounded = (positive + half_lsb) >> shift;
    assign activation = rounded > 33'd127 ? 8'd127 : rounded[7:0];
endmodule
