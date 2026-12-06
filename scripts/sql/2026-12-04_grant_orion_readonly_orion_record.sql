-- orion_readonly SELECT on the Docker door record mirror (safe-sandbox A2).
GRANT SELECT ON public.orion_docker_call TO orion_readonly;
GRANT SELECT ON public.orion_turn_step TO orion_readonly;
