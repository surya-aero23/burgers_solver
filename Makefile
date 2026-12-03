# Run the solvers in solvers/ on an input file, then optional analysis from
# scripts/. Run make from this folder.
#
# Initial value problem (front tracking), input files in ivp_inputs/:
#
#   make solve          run the solver only
#   make convergence    run the solver, then the convergence study of the tests
#   make postprocess    run the solver, then x-t plots, GIFs and diagnostics
#   make compare A=ivp_inputs/ivp_irreversibility_A.txt B=ivp_inputs/ivp_irreversibility_B.txt
#                       run both inputs, then the L1 / Linf distance between them
#   make complexity     random inputs for every M in M_LIST, run them all, then
#                       interactions and fronts against delta and M
#
# Another input file:  make solve INPUT=ivp_inputs/ivp_n_wave.txt
#
# Initial boundary value problem (finite volume method), input files in
# ibvp_inputs/, same pattern:
#
#   make ibvp-solve        run the solver only
#   make ibvp-convergence  run it, then the mesh convergence study of the tests
#   make ibvp-postprocess  run it, then x-t plots, GIFs and diagnostics
#
# Another input file:  make ibvp-solve IBVP_INPUT=ibvp_inputs/my_ibvp_input.txt

SOLVERS ?= solvers
SCRIPTS ?= scripts
INPUT   ?= ivp_inputs/ivp_input.txt
PYTHON  ?= python3
M_LIST  ?= 2 4 8 16 128
SEED    ?= 1

# $(call read_key,file,key): the value of "key = value" in file, without comments.
read_key = $(shell sed -n 's/^$(2)[ \t]*=[ \t]*\([^ \t\#]*\).*/\1/p' $(1) 2>/dev/null)

# $(call folder_of,file): results folder that the input file produces.
folder_of = $(call read_key,$(1),output_directory)/$(call read_key,$(1),problem_name)_$(subst float,fp,$(call read_key,$(1),precision))

OUTPUT      := $(call read_key,$(INPUT),output_directory)
FP          := $(subst float,fp,$(call read_key,$(INPUT),precision))
RUN_TESTS   := $(call read_key,$(INPUT),run_tests)
RUN_PROBLEM := $(call read_key,$(INPUT),run_problem)

PROBLEM_FOLDER      := $(call folder_of,$(INPUT))
TEST_FOLDERS        := $(foreach t,shock rarefaction interaction,$(OUTPUT)/$(t)_test_$(FP))
CONVERGENCE_FOLDERS := $(foreach t,rarefaction interaction,$(OUTPUT)/$(t)_test_$(FP))
RANDOM_FOLDERS      := $(foreach m,$(M_LIST),results/random_M$(m)_seed$(SEED)_fp64)

IBVP_INPUT       ?= ibvp_inputs/ibvp_input.txt
IBVP_OUTPUT      := $(call read_key,$(IBVP_INPUT),output_directory)
IBVP_FP          := $(subst float,fp,$(call read_key,$(IBVP_INPUT),precision))
IBVP_RUN_TESTS   := $(call read_key,$(IBVP_INPUT),run_tests)
IBVP_RUN_PROBLEM := $(call read_key,$(IBVP_INPUT),run_problem)
IBVP_PROBLEM_FOLDER := $(call folder_of,$(IBVP_INPUT))
IBVP_TEST_FOLDERS   := $(foreach t,rarefaction_inflow shock_formation shock_entry \
	transonic_rarefaction boundary_layer_jump boundary_layer_fan, \
	$(IBVP_OUTPUT)/$(t)_test_$(IBVP_FP))

.PHONY: solve convergence postprocess compare complexity clean
.PHONY: ibvp-solve ibvp-convergence ibvp-postprocess

solve:
	$(PYTHON) $(SOLVERS)/ivp_burgers.py $(INPUT)

convergence:
	@if [ "$(RUN_TESTS)" != "true" ]; then \
		echo "Set run_tests = true in $(INPUT): convergence needs the test runs."; \
		exit 1; \
	fi
	$(PYTHON) $(SOLVERS)/ivp_burgers.py $(INPUT)
	@for folder in $(CONVERGENCE_FOLDERS); do \
		$(PYTHON) $(SCRIPTS)/ivp_convergence.py $$folder || exit 1; \
	done

postprocess:
	$(PYTHON) $(SOLVERS)/ivp_burgers.py $(INPUT)
	@if [ "$(RUN_PROBLEM)" = "true" ]; then \
		$(PYTHON) $(SCRIPTS)/ivp_postprocess.py $(PROBLEM_FOLDER) || exit 1; \
	fi
	@if [ "$(RUN_TESTS)" = "true" ]; then \
		for folder in $(TEST_FOLDERS); do \
			$(PYTHON) $(SCRIPTS)/ivp_postprocess.py $$folder || exit 1; \
		done; \
	fi

compare:
	@if [ -z "$(A)" ] || [ -z "$(B)" ]; then \
		echo "Usage: make compare A=<input file> B=<input file>"; \
		exit 1; \
	fi
	$(PYTHON) $(SOLVERS)/ivp_burgers.py $(A)
	$(PYTHON) $(SOLVERS)/ivp_burgers.py $(B)
	$(PYTHON) $(SCRIPTS)/ivp_studies.py compare $(call folder_of,$(A)) $(call folder_of,$(B))

complexity:
	@for m in $(M_LIST); do \
		$(PYTHON) $(SCRIPTS)/ivp_studies.py random-input $$m $(SEED) || exit 1; \
		$(PYTHON) $(SOLVERS)/ivp_burgers.py ivp_inputs/ivp_random_M$${m}_seed$(SEED).txt \
			> /dev/null || exit 1; \
		echo "Solved ivp_inputs/ivp_random_M$${m}_seed$(SEED).txt"; \
	done
	$(PYTHON) $(SCRIPTS)/ivp_studies.py complexity $(RANDOM_FOLDERS)

ibvp-solve:
	$(PYTHON) $(SOLVERS)/ibvp_burgers.py $(IBVP_INPUT)

ibvp-convergence:
	@if [ "$(IBVP_RUN_TESTS)" != "true" ]; then \
		echo "Set run_tests = true in $(IBVP_INPUT): convergence needs the test runs."; \
		exit 1; \
	fi
	$(PYTHON) $(SOLVERS)/ibvp_burgers.py $(IBVP_INPUT)
	@for folder in $(IBVP_TEST_FOLDERS); do \
		$(PYTHON) $(SCRIPTS)/ibvp_convergence.py $$folder || exit 1; \
	done

ibvp-postprocess:
	$(PYTHON) $(SOLVERS)/ibvp_burgers.py $(IBVP_INPUT)
	@if [ "$(IBVP_RUN_PROBLEM)" = "true" ]; then \
		$(PYTHON) $(SCRIPTS)/ibvp_postprocess.py $(IBVP_PROBLEM_FOLDER) || exit 1; \
	fi
	@if [ "$(IBVP_RUN_TESTS)" = "true" ]; then \
		for folder in $(IBVP_TEST_FOLDERS); do \
			$(PYTHON) $(SCRIPTS)/ibvp_postprocess.py $$folder || exit 1; \
		done; \
	fi


CLEAN_DIR ?= results

clean:
	@if [ -z "$(CLEAN_DIR)" ] || [ ! -d "$(CLEAN_DIR)" ]; then \
		echo "Folder '$(CLEAN_DIR)' not found; nothing deleted."; \
		exit 1; \
	fi
	rm -rf $(CLEAN_DIR)/*_test_fp*
	rm -rf $(CLEAN_DIR)/random_M*_seed*_fp* $(CLEAN_DIR)/complexity
	rm -rf $(CLEAN_DIR)/compare_*
	rm -rf $(CLEAN_DIR)/irreversibility_*
	rm -rf $(CLEAN_DIR)/n_wave_*
	rm -rf $(CLEAN_DIR)/sine_inflow_*
