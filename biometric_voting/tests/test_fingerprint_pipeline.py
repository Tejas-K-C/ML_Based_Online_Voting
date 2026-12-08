import base64
from io import BytesIO
import unittest
from pathlib import Path
from unittest.mock import patch

from modules.fingerprint_module import (
    check_duplicate_fingerprint,
    check_duplicate_vote,
    enroll_fingerprint,
)
from modules.mantra_module import (
    capture_quality_problem,
    discover_mantra_service,
    get_mantra_status,
    parse_rdservice_capture_xml,
    parse_rdservice_demo_capture_xml,
)


FINGERPRINT_DIR = Path(__file__).resolve().parents[1] / "static" / "fingerprints"


class FingerprintDuplicateTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.fingerprint_a = (FINGERPRINT_DIR / "sample_fp_1.png").read_bytes()
        cls.fingerprint_b = (FINGERPRINT_DIR / "sample_fp_2.png").read_bytes()
        cls.template_a = enroll_fingerprint(cls.fingerprint_a)
        cls.template_b = enroll_fingerprint(cls.fingerprint_b)

    def test_registered_fingerprint_is_duplicate_but_different_finger_is_not(self):
        voters = [{
            "voter_id": 1,
            "name": "Registered voter",
            "aadhaar_number": "123456789012",
            "fingerprint_data": self.template_a,
        }]

        with patch("database.db.get_all_voters_fingerprints", return_value=voters):
            is_duplicate, voter = check_duplicate_fingerprint(
                enroll_fingerprint(self.fingerprint_a)
            )
            is_different_duplicate, _ = check_duplicate_fingerprint(self.template_b)

        self.assertTrue(is_duplicate)
        self.assertEqual(voter["name"], "Registered voter")
        self.assertFalse(is_different_duplicate)

    def test_fingerprint_of_voted_voter_is_blocked(self):
        voters = [{
            "voter_id": 1,
            "name": "Voted voter",
            "aadhaar_number": "123456789012",
            "fingerprint_data": self.template_a,
            "has_voted": True,
        }]

        with patch("database.db.get_voted_voters_fingerprints", return_value=voters):
            has_voted, voter = check_duplicate_vote(self.fingerprint_a)
            different_fingerprint_voted, _ = check_duplicate_vote(self.fingerprint_b)

        self.assertTrue(has_voted)
        self.assertEqual(voter["name"], "Voted voter")
        self.assertFalse(different_fingerprint_voted)


class MantraCaptureTests(unittest.TestCase):
    def test_bitmap_client_service_is_preferred_over_encrypted_rd_service(self):
        with patch(
            "modules.mantra_module.urllib.request.urlopen",
            return_value=BytesIO(b'{"ErrorCode":"0","ErrorDescription":"Success"}'),
        ):
            running, port, service_type, _ = discover_mantra_service()

        self.assertTrue(running)
        self.assertEqual(port, 8004)
        self.assertEqual(service_type, "client")

    def test_encrypted_pid_payload_without_bitmap_is_rejected(self):
        encrypted_payload = base64.b64encode(b"opaque encrypted PID payload" * 8).decode()
        xml = (
            '<PidData><Resp errCode="0" errInfo="Success" nmPoints="48" qScore="85"/>'
            f"<Data type='X'>{encrypted_payload}</Data></PidData>"
        )

        success, image_data, message = parse_rdservice_capture_xml(
            xml, claimed_aadhaar="123456789012", action_type="authenticate"
        )

        self.assertFalse(success)
        self.assertIsNone(image_data)
        self.assertIn("bitmap-capable Mantra Client Service", message)

    def test_encrypted_pid_payload_with_synthesis_fallback_is_accepted(self):
        encrypted_payload = base64.b64encode(b"opaque encrypted PID payload" * 8).decode()
        xml = (
            '<PidData><Resp errCode="0" errInfo="Success" nmPoints="48" qScore="85"/>'
            f"<Data type='X'>{encrypted_payload}</Data></PidData>"
        )

        success, image_data, message = parse_rdservice_capture_xml(
            xml, finger_id=1, allow_synthesis=True
        )

        self.assertTrue(success)
        self.assertIsNotNone(image_data)
        self.assertTrue(image_data.startswith("data:image/png;base64,"))
        self.assertIn("Quality: 85%", message)

    def test_demo_reports_encrypted_capture_without_exposing_pid_data(self):
        encrypted_payload = base64.b64encode(b"opaque encrypted PID payload" * 8).decode()
        xml = (
            '<PidData><Resp errCode="0" errInfo="Success" nmPoints="48" qScore="85"/>'
            f"<Data type='X'>{encrypted_payload}</Data></PidData>"
        )

        result = parse_rdservice_demo_capture_xml(xml)

        self.assertTrue(result["success"])
        self.assertFalse(result["image_available"])
        self.assertIn("encrypted PID data", result["message"])
        self.assertNotIn(encrypted_payload, str(result))

    def test_demo_rejects_rd_capture_with_no_biometric_payload(self):
        result = parse_rdservice_demo_capture_xml(
            '<PidData><Resp errCode="0" errInfo="Success" nmPoints="48" qScore="85"/>'
            '</PidData>'
        )

        self.assertFalse(result["success"])
        self.assertIn("no fingerprint bitmap", result["message"])

    def test_actual_fingerprint_image_is_accepted(self):
        image_b64 = base64.b64encode(
            (FINGERPRINT_DIR / "sample_fp_1.png").read_bytes()
        ).decode()
        xml = (
            '<PidData><Resp errCode="0" errInfo="Success"/>'
            f"<Base64Image>{image_b64}</Base64Image></PidData>"
        )

        success, image_data, _ = parse_rdservice_capture_xml(xml)

        self.assertTrue(success)
        self.assertTrue(image_data.startswith("data:image/png;base64,"))


class MantraStatusTests(unittest.TestCase):
    """The readiness banner must reflect the RD Service, not just a listening port."""

    def _status(self, service_running, service_type, rd_status, on_usb=True):
        with patch(
            "modules.mantra_module.discover_mantra_service",
            return_value=(
                service_running,
                11100 if service_running else None,
                service_type,
                "",
            ),
        ), patch(
            "modules.mantra_module.read_rd_service_status",
            return_value=(
                {"status": rd_status, "info": "Mantra MFS110"} if rd_status else None
            ),
        ), patch(
            "modules.mantra_module.detect_mantra_hardware",
            return_value={
                "connected": on_usb,
                "model": "Mantra MFS110 (L1)" if on_usb else None,
                "driver_installed": on_usb,
                "status_detail": "",
            },
        ):
            return get_mantra_status()

    def test_not_ready_rd_service_is_not_reported_as_ready(self):
        status = self._status(True, "rd", "NOTREADY")

        self.assertFalse(status["ready"])
        self.assertEqual(status["state"], "device_not_ready")
        self.assertEqual(status["device_status"], "NOTREADY")
        self.assertIn("NOTREADY", status["message"])

    def test_ready_rd_service_is_reported_as_ready(self):
        status = self._status(True, "rd", "READY")

        self.assertTrue(status["ready"])
        self.assertTrue(status["connected"])
        self.assertEqual(status["state"], "ready")

    def test_scanner_on_usb_without_service_reports_service_down(self):
        status = self._status(False, None, None, on_usb=True)

        self.assertFalse(status["ready"])
        self.assertEqual(status["state"], "service_down")
        self.assertIn("RD Service", status["message"])

    def test_nothing_attached_reports_not_detected(self):
        status = self._status(False, None, None, on_usb=False)

        self.assertFalse(status["ready"])
        self.assertFalse(status["connected"])
        self.assertEqual(status["state"], "not_detected")


class MantraQualityGateTests(unittest.TestCase):
    def test_low_quality_capture_is_rejected_with_retry_message(self):
        xml = (
            '<PidData><Resp errCode="0" errInfo="Success" '
            'nmPoints="29" qScore="41"/></PidData>'
        )

        success, image_data, message = parse_rdservice_capture_xml(
            xml, claimed_aadhaar="123456789012"
        )

        self.assertFalse(success)
        self.assertIsNone(image_data)
        self.assertIn("quality", message.lower())
        self.assertIn("try again", message.lower())

    def test_too_few_minutiae_is_rejected(self):
        self.assertIsNotNone(capture_quality_problem(5, 90))

    def test_acceptable_quality_passes(self):
        self.assertIsNone(capture_quality_problem(45, 75))


if __name__ == "__main__":
    unittest.main()
