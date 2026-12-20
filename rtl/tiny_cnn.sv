// One serial MAC reused for 3x3 convolution and the binary dense head.
module tiny_cnn #(
    parameter integer SIDE = 16,
    parameter integer CHANNELS = 4,
    parameter ROM_PATH = "models/params.hex"
)(
    input  wire clk, reset,
    input  wire s_valid,
    output wire s_ready,
    input  wire signed [7:0] s_pixel,
    output wire m_valid,
    input  wire m_ready,
    output reg signed [31:0] score,
    output reg [31:0] cycles,
    output wire feature_valid,
    output wire [7:0] feature_value
);
    localparam integer PIXELS = SIDE * SIDE;
    localparam integer OUT = SIDE - 2;
    localparam integer AREA = OUT * OUT;
    localparam integer CONV_B = CHANNELS * 9;
    localparam integer DENSE_W = CONV_B + CHANNELS;
    localparam integer DENSE_B = DENSE_W + CHANNELS;
    localparam integer SHIFT = DENSE_B + 1;
    localparam integer XY_WIDTH = OUT > 1 ? $clog2(OUT) : 1;
    localparam integer CH_WIDTH = CHANNELS > 1 ? $clog2(CHANNELS) : 1;
    localparam [2:0] LOAD=0, INIT=1, CONV=2, ACT=3, POOL=4, DENSE=5, RESULT=6;

    reg [2:0] state;
    reg signed [7:0] pixels [0:PIXELS-1];
    reg [7:0] pooled [0:CHANNELS-1];
    reg signed [31:0] rom [0:SHIFT];
    reg [$clog2(PIXELS)-1:0] input_index;
    reg [XY_WIDTH-1:0] row, col;
    reg [1:0] kr, kc;
    reg [CH_WIDTH-1:0] channel;
    reg signed [31:0] acc;
    reg [$clog2(AREA*127+1)-1:0] activation_sum;
    initial $readmemh(ROM_PATH, rom);

    wire [31:0] pixel_address = (32'(row) + 32'(kr))*SIDE + 32'(col) + 32'(kc);
    wire [31:0] weight_address = state == DENSE ? DENSE_W + 32'(channel)
                                               : 9*32'(channel) + 3*32'(kr) + 32'(kc);
    wire signed [7:0] operand = state == DENSE ? pooled[channel] : pixels[pixel_address];
    wire signed [31:0] mac_result;
    mac8 pe(operand, rom[weight_address][7:0], acc, mac_result);
    relu_requant activation(acc, rom[SHIFT][4:0], feature_value);

    assign s_ready = state == LOAD;
    assign m_valid = state == RESULT;
    assign feature_valid = state == ACT;

    always @(posedge clk) begin
        if (reset) begin
            state <= LOAD;
            input_index <= 0;
            score <= 0;
            cycles <= 0;
            row <= 0;
            col <= 0;
            kr <= 0;
            kc <= 0;
            channel <= 0;
            acc <= 0;
            activation_sum <= 0;
        end else begin
            if (state != LOAD && state != RESULT)
                cycles <= cycles + 1;
            case (state)
                LOAD: if (s_valid) begin
                    pixels[input_index] <= s_pixel;
                    cycles <= input_index == 0 ? 32'd1 : cycles + 1;
                    if (input_index == PIXELS-1) begin
                        input_index <= 0;
                        state <= INIT;
                    end else begin
                        input_index <= input_index + 1'b1;
                    end
                end else if (input_index != 0) begin
                    cycles <= cycles + 1;
                end
                INIT: begin
                    row <= 0;
                    col <= 0;
                    kr <= 0;
                    kc <= 0;
                    channel <= 0;
                    activation_sum <= 0;
                    acc <= rom[CONV_B];
                    state <= CONV;
                end
                CONV: begin
                    acc <= mac_result;
                    if (kc == 2) begin
                        kc <= 0;
                        if (kr == 2) begin
                            kr <= 0;
                            state <= ACT;
                        end else begin
                            kr <= kr + 1'b1;
                        end
                    end else begin
                        kc <= kc + 1'b1;
                    end
                end
                ACT: begin
                    activation_sum <= activation_sum + feature_value;
                    acc <= rom[CONV_B + 32'(channel)];
                    state <= CONV;
                    if (col == OUT-1) begin
                        col <= 0;
                        if (row == OUT-1) begin
                            row <= 0;
                            state <= POOL;
                        end else begin
                            row <= row + 1'b1;
                        end
                    end else begin
                        col <= col + 1'b1;
                    end
                end
                POOL: begin
                    pooled[channel] <= 8'((32'(activation_sum) + AREA/2) / AREA);
                    activation_sum <= 0;
                    if (channel == CHANNELS-1) begin
                        channel <= 0;
                        acc <= rom[DENSE_B];
                        state <= DENSE;
                    end else begin
                        channel <= channel + 1'b1;
                        acc <= rom[CONV_B + 32'(channel) + 1];
                        state <= CONV;
                    end
                end
                DENSE: begin
                    acc <= mac_result;
                    if (channel == CHANNELS-1) begin
                        score <= mac_result;
                        state <= RESULT;
                    end else begin
                        channel <= channel + 1'b1;
                    end
                end
                RESULT: if (m_ready) state <= LOAD;
                default: state <= LOAD;
            endcase
        end
    end
endmodule
