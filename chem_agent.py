
from ctypes import ArgumentError
import enum
from rich.logging import RichHandler
import logging
from langgraph.graph import StateGraph, END, START
from langchain_ollama import OllamaLLM
from icecream import ic
from rdkit import Chem
from rdkit.Chem import AllChem, Draw
from pyscf import gto, scf
from PIL import ImageDraw, ImageFont
from urllib.parse import quote
import requests
import click
import datetime
import os
import subprocess
from rich.console import Console
from rich.panel import Panel
from optimiser import Optimiser

console = Console()

logger = logging.getLogger("chem_agent")
file_handler = logging.FileHandler("chem_agent.log")
file_handler.setLevel(logging.INFO)
file_handler.setFormatter(
    logging.Formatter("%(asctime)s %(levelname)s %(message)s")
)
rich_handler = RichHandler()
rich_handler.setLevel(logging.INFO)
logging.basicConfig(
    level=logging.INFO,
    format="%(message)s",
    datefmt="[%X]",
    handlers=[rich_handler, file_handler]
)

llm = OllamaLLM(model="llama3.2")

class NextStep(enum.Enum):
    quit = enum.auto()
    optimise_energy = enum.auto()


class ChemistState(dict):
    initial_prompt: str

    molecule_plain_text: str
    molecule_smiles: str
    molecule_rdkit: Chem.rdchem.Mol

    molecule_atoms: list[tuple[str, tuple[float, float, float]]]
    molecule_pyscf: gto.Mole

    molecule_energy: float

    molecule_image: Draw.MolToImage

    what_to_do_next: NextStep

def understand_initial_prompt(state:ChemistState):
    prompt = f"""You are a chemist. A user will give you an question and ask you some information about a molecule.
    Do not give any explanation, just output the molecule from the prompt.
    You need to extract the name of the molecule that the user gives you.
    You should just return the name of the molecule.
    If the user does not provide a question related to a molecule, respond "invalid".

    Here is a list of example:

    - User: "What is the structure of caffeine?"
      You: "caffeine"

    - User: "Tell me about the molecule ibuprofen."
      You: "ibuprofen"

    This is your input:
    {state["initial_prompt"]}
    """
    molecule_plain_text = llm.invoke(prompt).strip()
    if molecule_plain_text.lower() == "invalid":
        logger.warning("[Initial Prompt]: Invalid molecule name provided: %s", state["initial_prompt"])
        return {
            "molecule_plain_text": "invalid",
        }
    logger.info("[Initial Prompt]: Extracted molecule name: %s", molecule_plain_text)
    return {
        "molecule_plain_text": molecule_plain_text,
    }

def _get_rdkit_from_smiles(smiles:str) -> Chem.rdchem.Mol:
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        raise ArgumentError("Invalid SMILES string")
    mol = Chem.AddHs(mol)
    return mol

def convert_to_smiles_cactus(state:ChemistState):
    molecule_plain_text = state["molecule_plain_text"]
    try:
        url = 'http://cactus.nci.nih.gov/chemical/structure/' + quote(molecule_plain_text) + '/smiles'
        molecule_smiles = requests.get(url).text
        logger.info("[SMILES CACTUS translator]: %s parsed to %s", molecule_plain_text, molecule_smiles)
        mol = _get_rdkit_from_smiles(molecule_smiles)
    except Exception as e:
        logger.warning("[SMILES CACTUS translator]: Failed to parse the molecule %s, tentative SMILES: %s", state['molecule_plain_text'], molecule_smiles)
        logger.warning(e)
        return {
            "molecule_smiles": "invalid",
            "molecule_rdkit": None,
        }
    else:
        return {
            "molecule_smiles": molecule_smiles,
            "molecule_rdkit": mol,
        }

def convert_to_smiles_llm(state: ChemistState):
    prompt = f"""You are a chemist. You will be given a molecule in plain text, and you will need to convert it to the SMILES format.
    Do not give any explanation, just output the molecule in the correct format.
    You shouldn't include the Hydrogen atoms in the molecule.
    If the molecule is already in SMILES format, respond with the input.
    If the string provided isn't an molecule, respond "invalid".

    Here is a list of examples:

    - User: "water"
      You: "O"

    - User: "H2O"
      You: "O"

    - User: "ethanol"
      You: "OCC"

    - User: "Paddington bear"
      You: "invalid"

    This is your input:
    {state['molecule_plain_text']}
    """
    max_tries = 5
    for _ in range(max_tries):
        molecule_smiles = llm.invoke(prompt).strip()
        try:
            mol = _get_rdkit_from_smiles(molecule_smiles)
        # except Boost.Python.ArgumentError as e:
        except Exception as e:
            logger.warning("[SMILES LLM translator]: Failed to parse the molecule %s, tentative SMILES: %s", state['molecule_plain_text'], molecule_smiles)
            logger.debug(e)
        else:
            logger.info("[SMILES LLM translator]: Found a legit SMILES for the molecule %s: %s", state['molecule_plain_text'], molecule_smiles)
            return {
                "molecule_smiles": molecule_smiles,
                "molecule_rdkit": mol,
            }
    return {
        "molecule_smiles": "invalid",
        "molecule_rdkit": None,
    }

def convert_to_3d(state:ChemistState):
    if state["molecule_rdkit"] is None:
        logger.warning("[3D Conversion]: Invalid molecule representation.")
        return {
            "molecule_atoms": None,
        }

    mol = state["molecule_rdkit"]
    AllChem.EmbedMolecule(mol, AllChem.ETKDG())
    conf = mol.GetConformer()

    atoms = []
    for atom in mol.GetAtoms():
        pos = conf.GetAtomPosition(atom.GetIdx())
        atoms.append((atom.GetSymbol(), (pos.x, pos.y, pos.z)))
    logger.info(f"[3D Atoms]: {atoms}")
    return {"molecule_atoms": atoms}

def convert_to_pyscf(state:ChemistState):
    if state["molecule_atoms"] is None:
        return {
            "molecule_pyscf": None,
        }

    molecule_pyscf = gto.Mole()
    molecule_pyscf.atom = state['molecule_atoms']
    molecule_pyscf.basis = 'sto-3g'
    molecule_pyscf.build()
    logger.info(f"[PySCF Molecule]: {molecule_pyscf.atom}")
    return {"molecule_pyscf": molecule_pyscf}

def calculate_molecular_energy(state: ChemistState):
    if state["molecule_pyscf"] is None:
        return {"molecule_energy": None}

    mf = scf.RHF(state["molecule_pyscf"])
    energy = mf.kernel()
    logger.info(f"[Molecular Energy]: {energy}")
    return {"molecule_energy": energy}

def plot_molecule(state: ChemistState):
    if state["molecule_rdkit"] is None:
        return {"molecule_image": None}

    img = Draw.MolToImage(state["molecule_rdkit"], size=(1000, 1000))
    draw = ImageDraw.Draw(img)
    #font = ImageFont.load_default()
    font = ImageFont.truetype("/System/Library/Fonts/Times.ttc", 40)
    draw.text((50, 50), f"{state['molecule_plain_text'].capitalize()} ({state['molecule_smiles']}) molecule structure", fill="black", font=font)
    draw.text((50, 100), f"Hartree-Fock energy: {state.get('molecule_energy', 0):.2f} hartrees", fill="black", font=font)

    return {
        "molecule_image": img
    }


def display_response(state: ChemistState):
    file_name = f"{state.get('molecule_plain_text', 'unknown')}_{datetime.datetime.now().strftime('%Y%m%d_%H%M%S')}.png"

    text = f"""SMILES: {state.get('molecule_smiles')}
Hartree-Fock energy: {state.get('molecule_energy', 0):.2f} hartrees
"""

    if "molecule_image" in state:
        image_path = f"{os.getcwd()}/{file_name}"
        text += f"Image: [link=file://{image_path}]{file_name}[/]"
        state["molecule_image"].save(file_name)
        subprocess.run(["open", image_path])
    else:
        text += "Failed to generate molecule image"

    console.print(
        Panel(
            text,
            title=f"{state['molecule_plain_text'].capitalize()} properties",
            expand=False
        )
    )


graph = StateGraph(ChemistState)
graph.add_node("understand_initial_prompt", understand_initial_prompt)
graph.add_node("convert_to_smiles_cactus", convert_to_smiles_cactus)
graph.add_node("convert_to_smiles_llm", convert_to_smiles_llm)
graph.add_node("convert_to_3d", convert_to_3d)
graph.add_node("convert_to_pyscf", convert_to_pyscf)
graph.add_node("calculate_molecular_energy", calculate_molecular_energy)
graph.add_node("plot_molecule", plot_molecule)
graph.add_node("display_response", display_response)
graph.add_node("prompt_user_for_next_steps", prompt_user_for_next_steps)
graph.add_node("optimise_energy", optimise_energy)




graph.add_edge(START, "understand_initial_prompt")
graph.add_edge("understand_initial_prompt", "convert_to_smiles_cactus")
graph.add_conditional_edges( # Skip convert_to_smiles_llm if cactus was successful
    "convert_to_smiles_cactus",
    lambda state: "invalid" if state["molecule_smiles"].strip() == "invalid" else "valid",
    {
        "invalid": "convert_to_smiles_llm",
        "valid": "convert_to_3d"
    }
)
graph.add_edge("convert_to_smiles_llm", "convert_to_3d")
graph.add_edge("convert_to_3d", "convert_to_pyscf")
graph.add_edge("convert_to_pyscf", "calculate_molecular_energy")
graph.add_edge("calculate_molecular_energy", "plot_molecule")
graph.add_edge("plot_molecule", "display_response")
graph.add_edge("display_response", END)

agent = graph.compile()

