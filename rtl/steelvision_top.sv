module steelvision_top #(
    parameter integer TIMEOUT_CYCLES = 12000,
    parameter ROM_PATH = "models/params.hex"
)(
    input wire clk, reset,
    input wire start, invalid,
    output wire start_ready,
    input wire signed [31:0] accept_limit, reject_limit,
    input wire s_valid,
    output wire s_ready,
    input wire signed [7:0] s_pixel,
    input wire decision_ready,
    output wire decision_valid,
    output wire [2:0] decision,
    output wire signed [31:0] score,
    output wire [31:0] cycles,
    output wire feature_valid,
    output wire [7:0] feature_value
);
    wire pixel_ready, prediction_valid;
    wire inspecting = decision == 3'd1;
    wire abort_tile = invalid || decision == 3'd5;
    assign s_ready = inspecting && pixel_ready && !invalid;

    tiny_cnn #(.ROM_PATH(ROM_PATH)) cnn(
        .clk(clk), .reset(reset || abort_tile), .s_valid(s_valid && inspecting),
        .s_ready(pixel_ready), .s_pixel(s_pixel), .m_valid(prediction_valid),
        .m_ready(inspecting), .score(score), .cycles(cycles),
        .feature_valid(feature_valid), .feature_value(feature_value)
    );
    quality_controller #(.TIMEOUT_CYCLES(TIMEOUT_CYCLES)) controller(
        .clk(clk), .reset(reset), .start(start), .invalid(invalid),
        .accept_limit(accept_limit), .reject_limit(reject_limit),
        .prediction_valid(prediction_valid), .prediction_score(score),
        .decision_ready(decision_ready), .start_ready(start_ready),
        .decision_valid(decision_valid), .state(decision)
    );
endmodule
