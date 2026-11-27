"""Final review #7: an unexpected exception inside /init must not escape the service callback."""
import rclpy

from jax_interfaces.srv import Init
from jax_robot.init_service import InitService


def test_unexpected_exception_is_reported():
    rclpy.init(domain_id=99)              # own domain: this in-process /init must not answer the vcan tests
    node = None
    try:
        node = InitService()

        def boom(*a, **k):
            raise ValueError("boom")
        node._wait = boom
        res = node._on_init(Init.Request(skip_table_check=True), Init.Response())
        assert res.success is False and "internal error" in res.message and "boom" in res.message, res.message
    finally:
        if node is not None:
            node.destroy_node()
        rclpy.shutdown()
