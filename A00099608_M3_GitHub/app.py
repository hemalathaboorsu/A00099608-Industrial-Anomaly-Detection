"""Local Flask UI for product inspection."""
from flask import Flask, render_template, jsonify, request
from inference import Inspector, InputError, LIMIT
from base64 import b64encode

app = Flask(__name__)
app.config['MAX_CONTENT_LENGTH'] = LIMIT + 65536
engine = Inspector()

@app.after_request
def privacy(response):
    response.headers['Cache-Control']='no-store'
    response.headers['X-Content-Type-Options']='nosniff'
    return response

@app.errorhandler(413)
def above_limit(_):
    return jsonify(error='The image exceeds 8 MB. Choose a smaller file.'),413

@app.get('/')
def index():
    return render_template('index.html')

@app.post('/predict')
def predict():
    upload = request.files.get('image')
    if not upload or not upload.filename:
        return jsonify(error='Choose a non-empty PNG or JPEG image.'),400
    if not upload.filename.lower().endswith(('.png','.jpg','.jpeg')):
        return jsonify(error='Unsupported file type. Choose a PNG or JPEG image.'),400
    try:
        answer, heatmap = engine.predict(upload.read(LIMIT+1), request.form.get('category'))
    except InputError as e:
        return jsonify(error=str(e)),400
    return jsonify(**answer,heatmap='data:image/png;base64,'+b64encode(heatmap).decode('ascii'))

if __name__=='__main__':
    app.run(host='127.0.0.1',port=5000,debug=False,threaded=False)
