`timescale 1ns/1ps
module tb_snn_preprocess;
    localparam integer BENCH_CYCLES = 5000000;
    reg clk = 0;
    always #41.667 clk = ~clk;
    tri spi_sck, spi_mosi, spi_miso;
    tri1 flash_cs_n;
    reg host_drives = 1, host_sck = 0, host_mosi = 0, host_select = 1;
    assign spi_sck = host_drives ? host_sck : 1'bz;
    assign spi_mosi = host_drives ? host_mosi : 1'bz;
    assign flash_cs_n = host_select ? 1'bz : 1'b0;

    top_snn_preprocess #(.HANDOFF_CYCLES(80), .SETTLE_CYCLES(16),
        .BENCH_CYCLES(BENCH_CYCLES), .FLASH_HALF_PERIOD(1)) dut(
        .clk(clk), .spi_sck(spi_sck), .spi_mosi(spi_mosi),
        .spi_miso(spi_miso), .flash_cs_n(flash_cs_n)
    );

    reg [7:0] flash [0:255999];
    reg [15:0] tokens [0:1023];
    reg [31:0] expected [0:2];
    reg [7:0] command = 0, shift = 0;
    reg [23:0] address = 0;
    reg sleeping = 1;
    time last_wake = 0;
    integer bit_no = 0, octet = 0, frame_reads = 0, model_token_writes = 0;
    wire [7:0] incoming = {shift[6:0], spi_mosi};
    wire [7:0] rf_response = octet >= 4 && octet < 256004 ? flash[octet-4] : 8'hff;
    wire [7:0] id_response = octet == 1 ? 8'hef :
                             octet == 2 ? 8'h40 :
                             octet == 3 ? 8'h16 : 8'hff;
    wire [7:0] response = sleeping ? 8'hff :
                          command == 8'h9f ? id_response :
                          command == 8'h03 ? rf_response : 8'hff;
    assign spi_miso = flash_cs_n ? 1'bz : response[7-bit_no];

    always @(posedge spi_sck or posedge flash_cs_n) begin
        if (flash_cs_n) begin
            if (command == 8'hab) begin
                sleeping <= 0;
                last_wake <= $time;
            end
            if (command == 8'h03) begin
                if (address !== 24'h100000 || octet != 256004)
                    $fatal(1, "Wrong flash burst: address=%h, octets=%d", address, octet);
                frame_reads <= frame_reads + 1;
            end
            bit_no <= 0; octet <= 0; command <= 0; shift <= 0; address <= 0;
        end else begin
            if (host_drives) $fatal(1, "Host drove SCK during flash access");
            shift <= incoming;
            if (bit_no == 7) begin
                if (octet == 0) begin
                    command <= incoming;
                    if (incoming == 8'h9f && $time-last_wake < 10000)
                        $fatal(1, "Wake gap is too short");
                end else if (command == 8'h03 && octet <= 3)
                    address <= {address[15:0], incoming};
                bit_no <= 0; octet <= octet + 1;
            end else bit_no <= bit_no + 1;
        end
    end

    always @(posedge clk) if (dut.token_we) begin
        if (dut.token_waddr !== {model_token_writes[3:0],model_token_writes[9:4]})
            $fatal(1, "Unexpected token emission address at %d", model_token_writes);
        if (dut.token_data !== tokens[dut.token_waddr])
            $fatal(1, "Token %d got %d expected %d", dut.token_waddr, dut.token_data, tokens[dut.token_waddr]);
        model_token_writes <= model_token_writes + 1;
    end

    task automatic slot(input [15:0] tx, output [15:0] rx);
        integer b;
        begin
            for (b=15; b>=0; b=b-1) begin
                host_mosi = tx[b];
                repeat (24) @(negedge clk);
                rx[b] = spi_miso;
                host_sck = 1;
                repeat (24) @(negedge clk);
                host_sck = 0;
            end
        end
    endtask

    task automatic expect_slot(input [15:0] tx, input [15:0] expected_slot);
        reg [15:0] rx;
        begin
            slot(tx, rx);
            if (rx !== expected_slot)
                $fatal(1, "Slot %h got %h expected %h", tx, rx, expected_slot);
        end
    endtask

    task automatic align_slots;
        begin
            host_select = 0;
            repeat (20) @(negedge clk);
            host_select = 1;
            repeat (20) @(negedge clk);
        end
    endtask

    task automatic run(input [7:0] mode, input [31:0] expected_frames);
        reg [167:0] packet;
        reg [15:0] rx;
        reg [31:0] elapsed;
        integer i, start_reads;
        begin
            start_reads = frame_reads;
            expect_slot({8'h01, mode}, 16'h0000);
            expect_slot(16'h0000, 16'h01a1);
            expect_slot(16'h0147, 16'h0000);
            host_drives = 0;
            wait (dut.state == 11);
            @(negedge clk);
            if (flash_cs_n !== 1'b1 || spi_sck !== 1'bz || spi_mosi !== 1'bz)
                $fatal(1, "Flash bus was not released");
            host_drives = 1;
            align_slots();
            for (i=0; i<21; i=i+1) begin
                slot(16'h0000, rx);
                if (rx[15:8] !== 8'h01) $fatal(1, "Missing result byte %d", i);
                packet[i*8+:8] = rx[7:0];
            end
            elapsed = packet[47:16];
            if (packet[15:0] !== 16'h00d3 || packet[79:48] !== expected_frames ||
                packet[111:80] !== expected[0] || packet[119:112] !== 0)
                $fatal(1, "Wrong result packet: %h", packet);
            if (frame_reads-start_reads != expected_frames)
                $fatal(1, "Benchmark did not reread flash for every inference");
            if (mode == "I" && (packet[151:120] !== expected[1] ||
                packet[167:152] !== expected[2][15:0]))
                $fatal(1, "Wrong RF or token CRC: %h", packet);
            if (elapsed == 0 || (mode == "B" && elapsed < BENCH_CYCLES))
                $fatal(1, "Invalid cycle count: %d", elapsed);
            expect_slot(16'h0000, 16'h0000);
        end
    endtask

    initial begin
        $readmemh("build/vectors/rf.mem", flash);
        $readmemh("build/vectors/tokens.mem", tokens);
        $readmemh("build/vectors/result.mem", expected);
        repeat (20) @(negedge clk);
        align_slots();
        expect_slot(16'h0000, 16'h0000);
        expect_slot(16'h0148, 16'h0000);
        expect_slot(16'h0000, 16'h01b8);
        expect_slot(16'h0000, 16'h0101);
        expect_slot(16'h0000, 16'h0116);
        expect_slot(16'h0000, 16'h01cf);
        expect_slot(16'h0000, 16'h01b6);
        expect_slot(16'h0000, 16'h01c8);
        expect_slot(16'h0000, 16'h01ee);
        expect_slot(16'h0000, 16'h015e);
        expect_slot(16'h0000, 16'h014f);
        expect_slot(16'h0000, 16'h017b);
        run("I", 1);
        $display("PASS single frame: RF CRC, 1024 exact tokens, token CRC, and Q20 score");
        run("B", 2);
        if (model_token_writes != 3072) $fatal(1, "Wrong total token count");
        $display("PASS benchmark: two full flash-to-score passes with matching scores");
        $finish;
    end
    initial begin
        #1500000000;
        $fatal(1, "Simulation timeout");
    end
endmodule
