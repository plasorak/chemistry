import random
from rdkit import Chem
from deap import base, creator, tools, gp
from thermo import Joback
from rich.logging import RichHandler
from rich import print
import logging
import requests

logger = logging.getLogger("MoleculeOptimiser")
rich_handler = RichHandler()
rich_handler.setLevel(logging.INFO)
logging.basicConfig(
    level=logging.INFO,
    format="%(message)s",
    datefmt="[%X]",
    handlers=[rich_handler]
)


operating_temperature = 293.15 # K
min_operating_temperature = 253.15 # K
importance_operating_temperature = 0.003
importance_heat_capacity = 1.

population_size = 400
n_generations = 50


CACTUS = "https://cactus.nci.nih.gov/chemical/structure/{0}/{1}"

def smiles_to_iupac(smiles):
    rep = "iupac_name"
    url = CACTUS.format(smiles, rep)
    response = requests.get(url)
    response.raise_for_status()
    return response.text

def get_joback_tb_cpig(smiles):
    jb = Joback(smiles)
    Tb = jb.Tb(jb.counts)
    Cp_ig = jb.Cpig(operating_temperature)
    return Tb, Cp_ig

def score_temperature(Tb): ## Higher is worse
    return (Tb - min_operating_temperature) ** 2 * importance_operating_temperature if Tb > min_operating_temperature else 0

def score_molecule(smiles_arr):

    if smiles_arr == []:
        return 1e6, -1e6

    smiles = "".join(smiles_arr)
    try:
        mol = Chem.MolFromSmiles(smiles)
        if mol is None:
            return 1e6, -1e6
    except Exception as e:
        return 1e6, -1e6

    Tb, Cp_ig = get_joback_tb_cpig(smiles)
    return (
        score_temperature(Tb), # Higher is worse
        Cp_ig * importance_heat_capacity if Cp_ig > 0 else -1e6# Lower is worse
    )


creator.create(
    "FitnessMulti",
    base.Fitness,
    weights=(
        importance_operating_temperature,
        - importance_heat_capacity
    )
)

creator.create(
    "Individual",
    list,
    fitness=creator.FitnessMulti
)

toolbox = base.Toolbox()
allowed_atoms = [
    "C",
    "N",
    "O",
    "F",
    "Cl",
    "S",
    "I",
    # "b",
    # "c",
    # "n",
    # "o",
    # "p",
    # "s",
]

def random_smiles():
    return random.choice([["C", "C", "C"], ["Cl", "C", "O"], ["N", "C", "C", "O"]])


def add_replace_one_atom(individual):
    match random.choice([0, 1, 2]):
        case 0:
            index = random.randint(0, len(individual) - 1)
            individual[index] = random.choice(allowed_atoms)
        case 1:
            individual.append(random.choice(allowed_atoms)) # should in theory add it in the middle... but...
        case 2:
            index = random.randint(0, len(individual) - 1)
            del individual[index]
    return individual

def remove_unfit(pop):
    final_pop = []
    for ind in pop:

        if abs(ind.fitness.values[0]) < 1e6 and abs(ind.fitness.values[1]) < 1e6:
            final_pop.append(ind)
    return final_pop

def my_select_tournament(pop, final_pop_size): # buggy... should be doing >1 tournaments...
    final_pop = []
    population_copy = pop[:]
    while len(final_pop) < final_pop_size:
        contender_1 = population_copy.pop(random.randint(0, len(population_copy) - 1))
        contender_2 = population_copy.pop(random.randint(0, len(population_copy) - 1))
        winner = max([contender_1, contender_2], key=lambda ind: sum(ind.fitness.values))
        final_pop.append(winner)

    return final_pop

def my_best_individuals(pop, k):
    return sorted(pop, key=lambda ind: sum(ind.fitness.values))[:k]

toolbox.register("attr_smiles", random_smiles)
toolbox.register("individual", tools.initRepeat, creator.Individual, toolbox.attr_smiles, n=1)
toolbox.register("population", tools.initRepeat, list, toolbox.individual)
toolbox.register("mate", tools.cxUniform, indpb=0.2)
toolbox.register("mutate", add_replace_one_atom)#, indpb=0.2)
toolbox.register("remove_unfit", remove_unfit)
toolbox.register("select", my_best_individuals)
toolbox.register("evaluate", score_molecule)

population = [creator.Individual(toolbox.attr_smiles()) for _ in range(population_size)]
print(population)

for gen in range(n_generations):
    for ind in population:
        ind.fitness.values = toolbox.evaluate(ind)
    logger.info(f"Generation {gen}, population_size = {len(population)}, average_fitness_tb = {sum([ind.fitness.values[0] for ind in population]) / len(population)}, average_fitness_cp = {sum([ind.fitness.values[1] for ind in population]) / len(population)}")
    logger.info("Population:")
    for ind in population:
        logger.info(f" - {ind}, fitness_values: {ind.fitness.values}")

    #offspring = toolbox.select(population, len(population))
    offspring = toolbox.clone(population)

    for child1, child2 in zip(offspring[::2], offspring[1::2]):
        if random.random() < 0.2:
            logger.info(f"Mating {child1} with {child2}")
            toolbox.mate(child1, child2)
            logger.info(f"Gave {child1} and {child2}")

            child1.fitness.values = toolbox.evaluate(child1)
            child2.fitness.values = toolbox.evaluate(child2)

    for mutant in offspring:
        if random.random() < 0.1:
            logger.info(f"Mutating {mutant}")
            mutant = toolbox.mutate(mutant)
            logger.info(f"Gave {mutant}")
            mutant.fitness.values = toolbox.evaluate(mutant)

    population = toolbox.remove_unfit(offspring)

    if len(population) > 20:
        logger.info(f"Selecting best individuals {len(population)=}")
        population = toolbox.select(population, len(population)-10)


best_molecules = my_best_individuals(population, len(population))

print("Best molecules:")
considered_already = set()
count = 0
for b in best_molecules:
    if count > 10:
        break
    smiles = "".join(b)
    if smiles in considered_already:
        continue
    count += 1
    considered_already.add(smiles)
    try:
        iupac_name = smiles_to_iupac(smiles).capitalize().replace("/n", "")
    except:
        iupac_name = "Unknown"

    tb, cp = get_joback_tb_cpig(smiles)

    print(f"{b} ({iupac_name}), fitness_values: {b.fitness.values}, Tb: {tb:.2f} K, Cp: {cp:.2f} J/mol/K")