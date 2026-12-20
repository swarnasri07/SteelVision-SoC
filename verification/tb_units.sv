`timescale 1ns/1ps
module tb_units;
    reg clk=0, reset=1, start=0, invalid=0, prediction_valid=0, decision_ready=0;
    reg signed [31:0] accept_limit=-10, reject_limit=10, prediction_score=0;
    wire start_ready, decision_valid;
    wire [2:0] state;
    reg signed [7:0] sample, weight;
    reg signed [31:0] accumulator;
    reg [4:0] shift;
    wire signed [31:0] next_accumulator;
    wire [7:0] activation;

    always #5 clk = ~clk;
    mac8 mac(.*);
    relu_requant req(accumulator, shift, activation);
    quality_controller #(.TIMEOUT_CYCLES(5)) control(.*);

    task check(input logic condition, input string message);
        if (condition !== 1'b1) $fatal(1, "%s", message);
    endtask

    task math(
        input logic signed [7:0] s, w,
        input logic signed [31:0] a, expected_mac,
        input logic [4:0] sh,
        input logic [7:0] expected_activation
    );
        sample=s; weight=w; accumulator=a; shift=sh;
        #1;
        check(next_accumulator === expected_mac, "MAC mismatch");
        check(activation === expected_activation, "ReLU/requant mismatch");
    endtask

    task begin_inspection;
        check(start_ready && !decision_valid && state == 0, "IDLE");
        start=1;
        @(negedge clk);
        start=0;
        check(state == 1 && !decision_valid, "INSPECTING");
    endtask

    task acknowledge(input logic [2:0] expected);
        check(state == expected && decision_valid && !start_ready, "unexpected decision");
        start=1;
        repeat (2) @(negedge clk);
        start=0;
        check(state == expected && decision_valid, "stalled decision changed");
        decision_ready=1;
        @(negedge clk);
        decision_ready=0;
        check(state == 0 && start_ready && !decision_valid, "decision did not return to IDLE");
    endtask

    task classify(input logic signed [31:0] value, input logic [2:0] expected);
        begin_inspection();
        // The transaction must use latched thresholds.
        accept_limit=-100; reject_limit=100;
        prediction_score=value; prediction_valid=1;
        @(negedge clk);
        prediction_valid=0;
        acknowledge(expected);
        accept_limit=-10; reject_limit=10;
    endtask

    initial begin
        math(-128, -128, 0, 16384, 0, 0);
        math(-128, 127, 7, -16249, 2, 2);
        math(127, -128, 2, -16254, 2, 1);
        math(0, -128, 1, 1, 2, 0);
        math(127, 127, -1, 16128, 0, 0);
        math(-1, 1, 32'sh80000000, 32'sh7fffffff, 1, 0);
        math(1, 1, 32'sh7fffffff, 32'sh80000000, 31, 1);
        math(1, 1, 32'sh7fffffff, 32'sh80000000, 1, 127);
        math(0, 0, 506, 506, 2, 127);
        math(0, 0, 510, 510, 2, 127);
        math(0, 0, 126, 126, 0, 126);
        math(0, 0, 128, 128, 0, 127);
        repeat (2) @(negedge clk);
        reset=0;

        classify(-10, 2);
        classify(-9, 3);
        classify(9, 3);
        classify(10, 4);
        begin_inspection();
        invalid=1; prediction_valid=1;
        @(negedge clk);
        invalid=0; prediction_valid=0;
        acknowledge(5);
        begin_inspection();
        repeat (4) @(negedge clk);
        check(state == 1, "timeout fired early");
        @(negedge clk);
        acknowledge(5);
        begin_inspection();
        repeat (4) @(negedge clk);
        prediction_valid=1; prediction_score=10;
        @(negedge clk);
        prediction_valid=0;
        acknowledge(4);
        start=1; invalid=1;
        @(negedge clk);
        start=0; invalid=0;
        acknowledge(5);
        accept_limit=10; reject_limit=10;
        start=1;
        @(negedge clk);
        start=0;
        acknowledge(5);
        accept_limit=-10;
        begin_inspection();
        reset=1;
        @(negedge clk);
        reset=0;
        check(start_ready && !decision_valid, "reset from inspection failed");
        $display("UNIT PASS: 12 arithmetic cases, 9 decisions and reset");
        $finish;
    end
endmodule
