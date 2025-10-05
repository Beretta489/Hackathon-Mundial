from flask import Flask, render_template, request, jsonify
from backend.queue_manager import add_to_queue, start_worker
import os

app = Flask(__name__)

# Inicia o worker em background assim que o app sobe
start_worker()

@app.route('/')
def home():
    # Página inicial (index)
    return render_template('index.html')

@app.route('/dashboard')
def dashboard():
    # Página da dashboard
    return render_template('dashboard.html')

@app.route('/process', methods=['POST'])
def process_tic():
    # Recebe o TIC enviado pelo front-end
    tic_id = request.form.get('tic_id')
    if not tic_id:
        return jsonify({'error': 'TIC ID ausente!'}), 400

    # Adiciona à fila de processamento (assíncrono)
    add_to_queue(tic_id)

    return jsonify({'message': f'TIC {tic_id} enviado para processamento.'})

if __name__ == '__main__':
    app.run(debug=True)

