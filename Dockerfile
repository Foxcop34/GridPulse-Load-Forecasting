FROM python:3.11-slim

WORKDIR /app

COPY gridpulse-pro/requirements.txt /app/gridpulse-pro/requirements.txt
RUN pip install --no-cache-dir -r /app/gridpulse-pro/requirements.txt

COPY data /app/data
COPY gridpulse-pro /app/gridpulse-pro

ENV HOST=0.0.0.0
ENV PORT=8080
EXPOSE 8080

CMD ["python", "gridpulse-pro/backend/server.py"]
