`timescale 1ns/1ps
module tb_flash_frame;
    reg clk = 0;
    always #41.667 clk = ~clk;
    tri spi_sck, spi_mosi, spi_miso;
    tri1 flash_cs_n;
    reg host_drives = 1, host_sck = 0, host_mosi = 0, host_select = 1;
    assign spi_sck = host_drives ? host_sck : 1'bz;
    assign spi_mosi = host_drives ? host_mosi : 1'bz;
    assign flash_cs_n = host_select ? 1'bz : 1'b0;

    top_flash_frame #(.HANDOFF_CYCLES(80)) dut(
        .clk(clk), .spi_sck(spi_sck), .spi_mosi(spi_mosi),
        .spi_miso(spi_miso), .flash_cs_n(flash_cs_n)
    );

    reg [7:0] command = 0, shift = 0, response;
    reg [23:0] address = 0;
    reg sleeping = 1;
    time last_wake = 0;
    integer bit_no = 0, octet = 0, frame_reads = 0;
    wire [7:0] incoming = {shift[6:0], spi_mosi};
    integer offset;
    always @* begin
        offset = octet-4;
        response = 8'hff;
        if (!sleeping && command == 8'h9f) begin
            case (octet)
                1: response = 8'hef;
                2: response = 8'h40;
                3: response = 8'h16;
                default: response = 8'hff;
            endcase
        end
        if (!sleeping && command == 8'h03 && octet >= 4)
            response = offset ^ (offset >> 8) ^ (offset >> 16);
    end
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

    task automatic slot(input [15:0] tx, input [15:0] expected);
        reg [15:0] rx;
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
            if (rx !== expected) $fatal(1, "Slot %h got %h expected %h", tx, rx, expected);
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

    initial begin
        repeat (20) @(negedge clk);
        align_slots();
        slot(16'h0000, 16'h0000);
        slot(16'h0148, 16'h0000);
        slot(16'h0000, 16'h01f2);
        slot(16'h0142, 16'h0000);
        slot(16'h0000, 16'h01a1);
        slot(16'h0147, 16'h0000);
        host_drives = 0;
        wait (frame_reads == 1);
        wait (!dut.owner);
        @(negedge clk);
        if (flash_cs_n !== 1'b1 || spi_sck !== 1'bz || spi_mosi !== 1'bz)
            $fatal(1, "Flash bus was not released");
        host_drives = 1;
        align_slots();
        // f3, status, 256000 little endian, zlib CRC-32 1605bad9 little endian.
        slot(16'h0000, 16'h01f3);
        slot(16'h0000, 16'h0100);
        slot(16'h0000, 16'h0100);
        slot(16'h0000, 16'h01e8);
        slot(16'h0000, 16'h0103);
        slot(16'h0000, 16'h0100);
        slot(16'h0000, 16'h01d9);
        slot(16'h0000, 16'h01ba);
        slot(16'h0000, 16'h0105);
        slot(16'h0000, 16'h0116);
        slot(16'h0000, 16'h0000);
        $display("PASS: exact 256000-byte flash burst, CRC-32, and SPI handoff");
        $finish;
    end
    initial begin
        #2100000000;
        $fatal(1, "Simulation timeout");
    end
endmodule
