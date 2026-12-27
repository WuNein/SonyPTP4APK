package com.mya1.transfer.ptp;

import android.hardware.usb.UsbConstants;
import android.hardware.usb.UsbDevice;
import android.hardware.usb.UsbInterface;

import java.util.Locale;

/**
 * Sony Alpha USB camera profile registry (focused on Sony A1 + Alpha E-mount bodies,
 * with clean fallback for any standard USB Still Image / MTP camera).
 */
public final class SonyCameraProfiles {
    public static final int VENDOR_SONY = 0x054c;
    public static final int VENDOR_NIKON = 0x04b0;
    public static final int VENDOR_CANON = 0x04a9;

    public static final class Profile {
        public final String displayName;
        public final String vendorName;
        public final int vendorId;

        public Profile(String displayName, String vendorName, int vendorId) {
            this.displayName = displayName;
            this.vendorName = vendorName;
            this.vendorId = vendorId;
        }
    }

    private static final String[] SONY_MODELS = new String[]{
            "Sony A1 II",
            "Sony A1",
            "Sony A9 III",
            "Sony A9 II",
            "Sony A7R V",
            "Sony A7R IV",
            "Sony A7 IV",
            "Sony A7S III",
            "Sony A7C II",
            "Sony A7C R",
            "Sony ZV-E1",
            "Sony A6700",
            "Sony A6600",
            "Sony A6400",
            "Sony A6100",
            "Sony FX30",
            "Sony FX3",
            "Sony ZV-E10 II",
            "Sony ZV-E10"
    };

    public static boolean isSupportedCamera(UsbDevice device) {
        if (device == null) return false;
        int vid = device.getVendorId();
        if (vid == VENDOR_SONY || vid == VENDOR_NIKON || vid == VENDOR_CANON) {
            return hasStillImageInterface(device);
        }
        return hasStillImageInterface(device);
    }

    public static boolean hasStillImageInterface(UsbDevice device) {
        for (int i = 0; i < device.getInterfaceCount(); i++) {
            UsbInterface iface = device.getInterface(i);
            if (iface.getInterfaceClass() == UsbConstants.USB_CLASS_STILL_IMAGE) {
                return true;
            }
        }
        return false;
    }

    public static Profile resolve(UsbDevice device) {
        if (device == null) {
            return new Profile("USB 相机", "Camera", 0);
        }
        int vid = device.getVendorId();
        String productName = device.getProductName();
        return resolveByName(vid, productName);
    }

    /** Pure Java helper for unit testing model normalization (e.g., "ILCE-1" -> "Sony A1"). */
    public static Profile resolveByName(int vendorId, String rawProductName) {
        if (vendorId == VENDOR_SONY) {
            if (rawProductName != null && !rawProductName.trim().isEmpty()) {
                String normalized = normalizeSonyName(rawProductName);
                String bestMatch = null;
                int bestLen = 0;
                for (String model : SONY_MODELS) {
                    String candidateNorm = normalizeSonyName(model);
                    if (normalized.equals(candidateNorm)
                            || (normalized.contains(candidateNorm) && candidateNorm.length() > bestLen)) {
                        // Avoid matching "a1" inside "a10" or "a1ii" incorrectly
                        if (candidateNorm.equals("a1") && normalized.contains("a12")) {
                            continue;
                        }
                        bestMatch = model;
                        bestLen = candidateNorm.length();
                    }
                }
                if (bestMatch != null) {
                    return new Profile(bestMatch, "Sony", vendorId);
                }
                return new Profile("Sony " + rawProductName.trim(), "Sony", vendorId);
            }
            return new Profile("Sony α (USB MTP)", "Sony", vendorId);
        }
        if (vendorId == VENDOR_NIKON) {
            String name = rawProductName != null && !rawProductName.trim().isEmpty()
                    ? rawProductName.trim() : "Nikon (USB PTP)";
            return new Profile(name, "Nikon", vendorId);
        }
        if (vendorId == VENDOR_CANON) {
            String name = rawProductName != null && !rawProductName.trim().isEmpty()
                    ? rawProductName.trim() : "Canon (USB PTP)";
            return new Profile(name, "Canon", vendorId);
        }
        String fallback = rawProductName != null && !rawProductName.trim().isEmpty()
                ? rawProductName.trim() : "USB PTP Camera";
        return new Profile(fallback, "USB", vendorId);
    }

    static String normalizeSonyName(String value) {
        String lower = value.toLowerCase(Locale.ROOT)
                .replace("sony", "")
                .replace("corporation", "")
                .replace("ilce", "a")
                .replace("ilme", "")
                .replace("iii", "3")
                .replace("ii", "2")
                .replace("m3", "3")
                .replace("m2", "2")
                .replace("m4", "4")
                .replace("m5", "5");
        return lower.replace("_", "").replace("-", "").replace(" ", "");
    }

    private SonyCameraProfiles() {}
}
