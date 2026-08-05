"""API-level tests using a stub detector (no real model weights required)."""

from __future__ import annotations

import base64

import pytest


class TestSystemEndpoints:
    def test_root(self, client) -> None:
        response = client.get("/")
        assert response.status_code == 200
        assert response.json()["docs"] == "/docs"

    def test_health(self, client) -> None:
        response = client.get("/api/health")
        assert response.status_code == 200
        body = response.json()
        assert body["status"] == "ok"
        assert body["model_loaded"] is True
        assert body["database_ready"] is True

    def test_model_info(self, client) -> None:
        response = client.get("/api/model")
        assert response.status_code == 200
        body = response.json()
        assert body["num_classes"] == 3
        assert "person" in body["class_names"].values()

    def test_openapi_schema_builds(self, client) -> None:
        assert client.get("/openapi.json").status_code == 200


class TestDetectEndpoint:
    def test_multipart_detection(self, client, jpeg_bytes) -> None:
        response = client.post(
            "/api/detect",
            files={"file": ("frame.jpg", jpeg_bytes, "image/jpeg")},
            data={"session_id": "t1"},
        )
        assert response.status_code == 200
        body = response.json()

        assert body["session_id"] == "t1"
        assert body["frame_id"] == 1
        assert body["width"] == 640 and body["height"] == 480
        assert len(body["detections"]) == 1
        assert body["detections"][0]["class_name"] == "person"
        assert body["annotated_image"].startswith("data:image/jpeg;base64,")
        assert body["performance"]["inference_ms"] == 10.0

    def test_return_image_false_skips_annotation(self, client, jpeg_bytes) -> None:
        response = client.post(
            "/api/detect",
            files={"file": ("f.jpg", jpeg_bytes, "image/jpeg")},
            data={"session_id": "t2", "return_image": "false"},
        )
        assert response.json()["annotated_image"] is None

    def test_frame_ids_increment_per_session(self, client, jpeg_bytes) -> None:
        ids = []
        for _ in range(3):
            response = client.post(
                "/api/detect",
                files={"file": ("f.jpg", jpeg_bytes, "image/jpeg")},
                data={"session_id": "t3"},
            )
            ids.append(response.json()["frame_id"])
        assert ids == [1, 2, 3]

    def test_sessions_are_isolated(self, client, jpeg_bytes) -> None:
        client.post("/api/detect", files={"file": ("f.jpg", jpeg_bytes, "image/jpeg")},
                    data={"session_id": "a"})
        client.post("/api/detect", files={"file": ("f.jpg", jpeg_bytes, "image/jpeg")},
                    data={"session_id": "a"})
        response = client.post("/api/detect", files={"file": ("f.jpg", jpeg_bytes, "image/jpeg")},
                               data={"session_id": "b"})
        assert response.json()["frame_id"] == 1

    def test_base64_endpoint(self, client, jpeg_bytes) -> None:
        response = client.post(
            "/api/detect/base64",
            json={
                "image": "data:image/jpeg;base64," + base64.b64encode(jpeg_bytes).decode(),
                "session_id": "t4",
            },
        )
        assert response.status_code == 200
        assert len(response.json()["detections"]) == 1

    def test_base64_without_data_uri_prefix(self, client, jpeg_bytes) -> None:
        response = client.post(
            "/api/detect/base64",
            json={"image": base64.b64encode(jpeg_bytes).decode(), "session_id": "t5"},
        )
        assert response.status_code == 200

    def test_image_endpoint_returns_jpeg(self, client, jpeg_bytes) -> None:
        response = client.post(
            "/api/detect/image",
            files={"file": ("f.jpg", jpeg_bytes, "image/jpeg")},
            data={"session_id": "t6"},
        )
        assert response.status_code == 200
        assert response.headers["content-type"] == "image/jpeg"
        assert response.headers["X-Detection-Count"] == "1"
        assert response.content[:2] == b"\xff\xd8"  # JPEG magic bytes

    # --- error handling ---------------------------------------------------- #
    def test_empty_upload_is_rejected(self, client) -> None:
        response = client.post(
            "/api/detect", files={"file": ("f.jpg", b"", "image/jpeg")}, data={"session_id": "e1"}
        )
        assert response.status_code == 400

    def test_corrupt_image_is_rejected(self, client) -> None:
        response = client.post(
            "/api/detect",
            files={"file": ("f.jpg", b"not a real jpeg", "image/jpeg")},
            data={"session_id": "e2"},
        )
        assert response.status_code == 400
        assert "decode" in response.json()["detail"].lower()

    def test_missing_image_field_is_rejected(self, client) -> None:
        assert client.post("/api/detect/base64", json={"session_id": "e3"}).status_code == 400

    def test_invalid_classes_filter_is_rejected(self, client, jpeg_bytes) -> None:
        response = client.post(
            "/api/detect",
            files={"file": ("f.jpg", jpeg_bytes, "image/jpeg")},
            data={"session_id": "e4", "classes": "person,car"},
        )
        assert response.status_code == 422

    def test_out_of_range_confidence_is_rejected(self, client, jpeg_bytes) -> None:
        response = client.post(
            "/api/detect",
            files={"file": ("f.jpg", jpeg_bytes, "image/jpeg")},
            data={"session_id": "e5", "confidence": "1.7"},
        )
        assert response.status_code == 422


class TestSessionEndpoints:
    def test_list_and_get(self, client, jpeg_bytes) -> None:
        client.post("/api/detect", files={"file": ("f.jpg", jpeg_bytes, "image/jpeg")},
                    data={"session_id": "s1"})

        listed = client.get("/api/detect/sessions").json()
        assert any(s["session_id"] == "s1" for s in listed)

        detail = client.get("/api/detect/sessions/s1").json()
        assert detail["frames_processed"] == 1

    def test_unknown_session_is_404(self, client) -> None:
        assert client.get("/api/detect/sessions/nope").status_code == 404

    def test_set_line(self, client) -> None:
        response = client.put(
            "/api/detect/sessions/s2/line",
            json={"start": {"x": 0.2, "y": 0.3}, "end": {"x": 0.8, "y": 0.7}, "enabled": True},
        )
        assert response.status_code == 200
        assert response.json()["line"]["start"]["x"] == 0.2

    def test_line_coordinates_must_be_normalised(self, client) -> None:
        response = client.put(
            "/api/detect/sessions/s3/line",
            json={"start": {"x": 5.0, "y": 0.3}, "end": {"x": 0.8, "y": 0.7}},
        )
        assert response.status_code == 422

    def test_reset_clears_frame_counter(self, client, jpeg_bytes) -> None:
        client.post("/api/detect", files={"file": ("f.jpg", jpeg_bytes, "image/jpeg")},
                    data={"session_id": "s4"})
        assert client.post("/api/detect/sessions/s4/reset").json()["frames_processed"] == 0

    def test_delete_session(self, client, jpeg_bytes) -> None:
        client.post("/api/detect", files={"file": ("f.jpg", jpeg_bytes, "image/jpeg")},
                    data={"session_id": "s5"})
        assert client.delete("/api/detect/sessions/s5").status_code == 204
        assert client.get("/api/detect/sessions/s5").status_code == 404


class TestWebSocket:
    def test_handshake_sends_ready(self, client) -> None:
        with client.websocket_connect("/ws/detect?session_id=w1") as ws:
            hello = ws.receive_json()
            assert hello["type"] == "ready"
            assert hello["session_id"] == "w1"
            assert "person" in hello["classes"].values()

    def test_ping_pong(self, client) -> None:
        with client.websocket_connect("/ws/detect?session_id=w2") as ws:
            ws.receive_json()
            ws.send_json({"type": "ping"})
            assert ws.receive_json() == {"type": "pong"}

    def test_frame_returns_result(self, client, jpeg_bytes) -> None:
        payload = "data:image/jpeg;base64," + base64.b64encode(jpeg_bytes).decode()
        with client.websocket_connect("/ws/detect?session_id=w3") as ws:
            ws.receive_json()
            ws.send_json({"type": "frame", "image": payload})
            message = ws.receive_json()

            assert message["type"] == "result"
            assert len(message["detections"]) == 1
            assert message["frame_id"] == 1

    def test_config_message_updates_line(self, client) -> None:
        with client.websocket_connect("/ws/detect?session_id=w4") as ws:
            ws.receive_json()
            ws.send_json({
                "type": "config",
                "confidence": 0.6,
                "line": {"start": {"x": 0.1, "y": 0.2}, "end": {"x": 0.9, "y": 0.8},
                         "enabled": True},
            })
            message = ws.receive_json()
            assert message["type"] == "config"
            assert message["line"]["start"]["x"] == 0.1

    def test_malformed_json_returns_error_not_disconnect(self, client) -> None:
        with client.websocket_connect("/ws/detect?session_id=w5") as ws:
            ws.receive_json()
            ws.send_text("{not json")
            assert ws.receive_json()["code"] == "bad_json"

            ws.send_json({"type": "ping"})  # connection still usable
            assert ws.receive_json()["type"] == "pong"

    def test_unknown_type_returns_error(self, client) -> None:
        with client.websocket_connect("/ws/detect?session_id=w6") as ws:
            ws.receive_json()
            ws.send_json({"type": "nonsense"})
            assert ws.receive_json()["code"] == "unknown_type"

    def test_bad_base64_returns_error(self, client) -> None:
        with client.websocket_connect("/ws/detect?session_id=w7") as ws:
            ws.receive_json()
            ws.send_json({"type": "frame", "image": "data:image/jpeg;base64,%%%not-base64%%%"})
            assert ws.receive_json()["type"] == "error"


def wait_for(predicate, timeout: float = 5.0, interval: float = 0.05):
    """Poll until ``predicate()`` returns something truthy, or time out.

    The detection writer flushes asynchronously, so stats assertions must wait
    for a condition rather than guess at a sleep duration.
    """
    import time

    deadline = time.monotonic() + timeout
    result = predicate()
    while not result and time.monotonic() < deadline:
        time.sleep(interval)
        result = predicate()
    return result


class TestStatsEndpoints:
    def test_live_stats(self, client, jpeg_bytes) -> None:
        client.post("/api/detect", files={"file": ("f.jpg", jpeg_bytes, "image/jpeg")},
                    data={"session_id": "st1"})
        body = client.get("/api/stats/live").json()
        assert body["active_sessions"] >= 1
        assert "writer" in body

    def test_history_is_persisted(self, client, jpeg_bytes) -> None:
        """Detections above the confidence floor must reach SQLite."""
        for _ in range(3):
            client.post("/api/detect", files={"file": ("f.jpg", jpeg_bytes, "image/jpeg")},
                        data={"session_id": "st2"})

        def fetch():
            body = client.get("/api/stats/detections?session_id=st2").json()
            return body if body["total"] >= 3 else None

        body = wait_for(fetch)
        assert body is not None, "detections never reached the database"
        assert body["items"][0]["object_name"] == "person"
        assert body["items"][0]["confidence"] == pytest.approx(0.9)

    def test_summary_groups_by_class(self, client, jpeg_bytes) -> None:
        for _ in range(2):
            client.post("/api/detect", files={"file": ("f.jpg", jpeg_bytes, "image/jpeg")},
                        data={"session_id": "st3"})

        def fetch():
            body = client.get("/api/stats/summary?session_id=st3").json()
            return body if body["total_detections"] >= 2 else None

        body = wait_for(fetch)
        assert body is not None, "summary never reflected the detections"
        assert body["by_class"][0]["object_name"] == "person"

    def test_pagination_bounds_are_enforced(self, client) -> None:
        assert client.get("/api/stats/detections?limit=0").status_code == 422
        assert client.get("/api/stats/detections?limit=99999").status_code == 422
        assert client.get("/api/stats/detections?offset=-1").status_code == 422

    def test_timeline_and_crossings_are_serialisable(self, client) -> None:
        assert client.get("/api/stats/timeline?minutes=5").status_code == 200
        assert client.get("/api/stats/crossings").status_code == 200

    def test_purge(self, client, jpeg_bytes) -> None:
        client.post("/api/detect", files={"file": ("f.jpg", jpeg_bytes, "image/jpeg")},
                    data={"session_id": "st4"})
        assert wait_for(
            lambda: client.get("/api/stats/detections?session_id=st4").json()["total"] >= 1
        ), "detection never reached the database"

        assert client.delete("/api/stats/detections?session_id=st4").status_code == 204
        assert client.get("/api/stats/detections?session_id=st4").json()["total"] == 0
