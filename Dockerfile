FROM python:3.12-slim
WORKDIR /app
COPY forecast.py .
ENTRYPOINT ["python", "forecast.py"]
