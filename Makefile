.PHONY: up down exit-test

up:
	docker compose up --build -d

down:
	docker compose down

exit-test:
	uv run python -m scripts.exit_test
