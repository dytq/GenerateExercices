build:
	docker compose build app
gen:
	docker compose run --rm app python generate.py $(ARGS)
search:
	docker compose run --rm app python search.py $(ARGS)
