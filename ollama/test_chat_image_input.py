import unittest

from pydantic import ValidationError

from . import server
from .inference_gateway import GatewayQueue
from .inference_supervisor import BackendEnded
from .server import ChatRequest


class ChatImageInputTests(unittest.TestCase):
    def request(self, url, stream):
        return ChatRequest(model='vision', stream=stream, messages=[{
            'role': 'user', 'content': [{'type': 'image_url', 'image_url': url}]
        }])

    def test_local_image_refused_before_enqueue(self):
        for stream in (False, True):
            for url in ('File:///tmp/image.png', {'url': 'file:///tmp/image.png'}):
                with self.subTest(stream=stream, url=url), self.assertRaisesRegex(
                        ValidationError, 'Send image bytes'):
                    self.request(url, stream)

    def test_inline_and_https_images_preserved(self):
        for url in ('data:image/png;base64,iVBORw0KGgo=', 'https://example.org/image.jpg'):
            part = {'url': url}
            req = self.request(part, False)
            self.assertEqual(req.messages[0]['content'][0]['image_url'], part)


class PersistedImageRequestTests(unittest.IsolatedAsyncioTestCase):
    async def test_old_local_request_fails_before_model_resolution(self):
        queue = GatewayQueue.__new__(GatewayQueue)
        queue.service = server
        queue.providers = {}
        call = {'operation': 'chat', 'body': {'model': 'vision', 'messages': [{
            'role': 'user', 'content': [{'type': 'image_url', 'image_url': {'url': 'file:///tmp/image.png'}}]
        }]}}
        with self.assertRaises(BackendEnded) as exc:
            await queue.execute({'model': 'vision'}, call)
        self.assertEqual(exc.exception.result['status'], 422)
