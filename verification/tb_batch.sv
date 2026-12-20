// One simulator process handles an entire sheet or vector suite.
`timescale 1ns/1ps
module tb_batch;
    reg clk=0, reset=1, start=0, invalid=0, s_valid=0, decision_ready=0;
    reg signed [7:0] s_pixel=0;
    reg signed [31:0] accept_limit, reject_limit;
    wire start_ready, s_ready, decision_valid, feature_valid;
    wire [2:0] decision;
    wire signed [31:0] score;
    wire [31:0] cycles;
    wire [7:0] feature_value;
    integer file_id, count, stalls, trace_on, i, j, value;
    string input_path;
    reg [2:0] held_decision;
    reg signed [31:0] held_score;

    always #5 clk = ~clk;
    steelvision_top dut(.*);

    always @(posedge clk) begin
        if (trace_on && feature_valid)
            $display("FEATURE %0d", feature_value);
    end

    task check(input logic condition, input string message);
        if (condition !== 1'b1) $fatal(1, "%s", message);
    endtask

    task begin_tile;
        check(start_ready && !s_ready, "idle handshake");
        start = 1;
        @(negedge clk);
        start = 0;
        check(!start_ready && s_ready && decision == 1, "inspect handshake");
    endtask

    initial begin
        check($value$plusargs("input=%s", input_path), "missing input file");
        trace_on = $test$plusargs("trace");
        if ($test$plusargs("wave")) begin
            $dumpfile("inspection.vcd");
            $dumpvars(1, tb_batch);
            $dumpvars(1, dut.cnn);
        end
        file_id = $fopen(input_path, "r");
        check(file_id != 0, "cannot read vectors");
        check($fscanf(file_id, "%d %d %d %d", count, accept_limit, reject_limit, stalls) == 4,
              "invalid header");
        repeat (2) @(negedge clk);
        reset = 0;

        // Exercise invalidation after a partial tile and synchronous reset in flight.
        if ($test$plusargs("protocol")) begin
            begin_tile();
            s_valid = 1;
            @(negedge clk);
            s_valid = 0;
            invalid = 1;
            @(negedge clk);
            invalid = 0;
            check(decision_valid && decision == 5 && !s_ready, "partial tile did not fault");
            decision_ready = 1;
            @(negedge clk);
            decision_ready = 0;
            begin_tile();
            s_valid = 1;
            @(negedge clk);
            reset = 1;
            @(negedge clk);
            reset = 0;
            s_valid = 0;
            check(start_ready && !decision_valid, "reset did not clear transaction");
        end

        for (i=0; i<count; i=i+1) begin
            begin_tile();
            for (j=0; j<256; j=j+1) begin
                if (j == 128 && stalls != 0) begin
                    s_valid = 0;
                    repeat (stalls) @(negedge clk);
                end
                check(s_ready, "unexpected pixel backpressure");
                check($fscanf(file_id, "%d", value) == 1, "truncated tile");
                s_pixel = value[7:0];
                s_valid = 1;
                @(negedge clk);
            end
            s_valid = 0;
            check(!s_ready, "accepted extra pixel");
            wait (decision_valid);
            @(negedge clk);
            check(decision >= 2 && decision <= 4, "unexpected inference fault");
            held_score = score;
            held_decision = decision;
            $display("RESULT %0d %0d %0d", score, cycles, decision);
            if (trace_on)
                $display("POOL %0d %0d %0d %0d",
                         dut.cnn.pooled[0], dut.cnn.pooled[1], dut.cnn.pooled[2], dut.cnn.pooled[3]);
            repeat (2) begin
                @(negedge clk);
                check(decision_valid && decision == held_decision && score == held_score && !s_ready,
                      "output changed under backpressure");
            end
            decision_ready = 1;
            @(negedge clk);
            decision_ready = 0;
        end
        $fclose(file_id);
        $display("BATCH PASS %0d", count);
        $finish;
    end
endmodule
