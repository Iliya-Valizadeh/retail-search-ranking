FROM python:3.12-slim
WORKDIR /app
COPY service/requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt
COPY service/*.py service/
COPY assets assets/
RUN useradd --system app
USER app
ENV ASSETS=/app/assets
EXPOSE 8000
HEALTHCHECK --interval=30s --start-period=20s CMD python -c "import urllib.request as u; u.urlopen('http://localhost:8000/health')"
CMD ["uvicorn", "app:app", "--app-dir", "service", "--host", "0.0.0.0", "--port", "8000"]
