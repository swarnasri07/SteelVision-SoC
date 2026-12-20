module quality_controller #(
    parameter integer TIMEOUT_CYCLES = 12000
)(
    input wire clk, reset,
    input wire start, invalid,
    input wire signed [31:0] accept_limit, reject_limit,
    input wire prediction_valid,
    input wire signed [31:0] prediction_score,
    input wire decision_ready,
    output wire start_ready, decision_valid,
    output reg [2:0] state
);
    localparam [2:0] IDLE=0, INSPECTING=1, ACCEPT=2, REVIEW=3, REJECT=4, FAULT=5;
    reg [$clog2(TIMEOUT_CYCLES+1)-1:0] elapsed;
    reg signed [31:0] low_limit, high_limit;
    assign start_ready = state == IDLE;
    assign decision_valid = state >= ACCEPT;

    always @(posedge clk) begin
        if (reset) begin
            state <= IDLE;
            elapsed <= 0;
            low_limit <= 0;
            high_limit <= 0;
        end else begin
            case (state)
                IDLE: if (start) begin
                    elapsed <= 0;
                    low_limit <= accept_limit;
                    high_limit <= reject_limit;
                    state <= (invalid || accept_limit >= reject_limit) ? FAULT : INSPECTING;
                end
                INSPECTING: begin
                    if (invalid) state <= FAULT;
                    else if (prediction_valid) begin
                        if (prediction_score <= low_limit) state <= ACCEPT;
                        else if (prediction_score >= high_limit) state <= REJECT;
                        else state <= REVIEW;
                    end else if (elapsed == TIMEOUT_CYCLES-1) state <= FAULT;
                    else elapsed <= elapsed + 1'b1;
                end
                ACCEPT, REVIEW, REJECT, FAULT: if (decision_ready) state <= IDLE;
                default: state <= IDLE;
            endcase
        end
    end
endmodule
