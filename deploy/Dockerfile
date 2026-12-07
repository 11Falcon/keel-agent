FROM python:3.12-slim
WORKDIR /app
COPY requirements.txt /tmp/
RUN pip install --no-cache-dir -r /tmp/requirements.txt
COPY keel/ ./keel
COPY llm_kit.py platform_kit.py course_kit.py ./
RUN mkdir -p /var/lib/keel && chown 10001 /var/lib/keel
USER 10001
EXPOSE 8080
CMD ["python", "-m", "keel"]
