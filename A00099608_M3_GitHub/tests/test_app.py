import unittest
from io import BytesIO
from app import app
from inference import ROOT

class Checks(unittest.TestCase):
    def test_uploads(self):
        client=app.test_client()
        self.assertEqual(client.get('/').status_code,200)
        for name,raw in [('bad.txt',b'hi'),('bad.png',b'not a png'),('empty.jpg',b'')]:
            r=client.post('/predict',data=dict(category='bottle',image=(BytesIO(raw),name)))
            self.assertEqual(r.status_code,400)
            self.assertTrue(r.json['error'])
        for c in ['bottle','capsule','hazelnut']:
            with (ROOT/'examples'/f'{c}.jpg').open('rb') as im:
                r=client.post('/predict',data=dict(category=c,image=(im,c+'.jpg')))
            self.assertEqual(r.status_code,200)
            self.assertTrue(r.json['heatmap'].startswith('data:image/png;base64,'))
            self.assertEqual(r.json['flag'],int(r.json['score']>r.json['threshold']))
            self.assertTrue(0<=r.json['confidence']<=1)
