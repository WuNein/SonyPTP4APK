package com.mya1.transfer.ui;

import com.mya1.transfer.ptp.PtpTransport;

/** Per-session state owned by the PTP reader. Never retry shutter or focus commands. */
final class LiveViewRetry {
    private int nextMs = 8;
    int misses, empty, other, waitMs;

    void success() {
        nextMs = 8;
    }

    int emptyFrame() {
        empty++;
        waitMs += 30;
        return 30;
    }

    int failure(Exception error) {
        // An A1 can return 0x200F between JPEG frames. Only shorten the wait
        // for this exact GetObject response in the live-view polling loop.
        if (error instanceof PtpTransport.PtpResponseException ptp) {
            return failure(ptp.operation, ptp.responseCode);
        }
        return failure(-1, -1);
    }

    int failure(int operation, int response) {
        if (operation == 0x1009 && response == 0x200F) {
            int delay = nextMs;
            nextMs = Math.min(120, nextMs * 2);
            misses++;
            waitMs += delay;
            return delay;
        }
        nextMs = 8;
        other++;
        waitMs += 120;
        return 120;
    }

    void clearStats() {
        misses = empty = other = waitMs = 0;
    }
}
