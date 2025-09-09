import sys
import os
from typing import Dict, List, Callable
from autogen import ConversableAgent, AssistantAgent
from dotenv import load_dotenv
from pydantic import BaseModel
from math import sqrt

LLM_CONFIG = {
    "config_list": [
        {"model": "gpt-4o-mini", "api_key": os.environ.get("OPENAI_API_KEY")}
    ]
}

PROMPTS = {
    "entrypoint_agent": "Agente que gerencia a coleta e análise de dados de restaurantes.",
    "data_fetch_agent": "Agente que recupera avaliações de restaurantes. Formato de saída obrigatório: {'nome do restaurante': ['avaliação1', 'avaliação2', ...]}",
    "review_analysis_agent": """Agente que analisa as avaliações e converte adjetivos em escores conforme a seguinte escala (não modificar, pois impacta o cálculo final):
        1 - horrível, nojento, terrível
        2 - ruim, desagradável, ofensivo
        3 - mediano, sem graça, irrelevante
        4 - bom, agradável, satisfatório
        5 - incrível, impressionante, surpreendente
        Formato de saída obrigatório: {'nome do restaurante': [[scores da comida], [scores do atendimento ao cliente]]}""",
    "score_agent": "Agente responsável pelo cálculo final da pontuação",
}


class LLMFunction(BaseModel):
    name: str
    description: str
    function: Callable
    register_for_llm: bool
    register_for_execution: bool


def fetch_restaurant_data(restaurant_name: str) -> Dict[str, List[str]]:
    restaurant_data = {}
    with open("restaurantes.txt", "r", encoding="utf-8") as file:
        for line in file:
            name, *reviews = line.strip().split(". ")
            restaurant_data[name] = reviews
    return str({restaurant_name: restaurant_data.get(restaurant_name, [])})


def calculate_overall_score(
    restaurant_name: str, food_scores: List[int], customer_service_scores: List[int]
) -> Dict[str, float]:

    # Calcula o número de avaliações disponíveis para comida e atendimento ao cliente
    N = min(len(food_scores), len(customer_service_scores))

    # Se não houver avaliações, retorna pontuação zero
    if N == 0:
        return {restaurant_name: 0.0}

    # Calcula a soma conforme a fórmula especificada
    total = 0.0
    for i in range(N):
        total += (
            sqrt(food_scores[i] ** 2 * customer_service_scores[i])
            * (1 / (N * sqrt(125)))
            * 10
        )

    # Retorna o nome do restaurante e a pontuação final arredondada para 3 casas decimais
    return {restaurant_name: round(total, 3)}


def get_data_fetch_agent_prompt(restaurant_query: str) -> str:
    # TODO
    # Função auxiliar opcional.
    # Pode ser útil organizar mensagens/prompts dentro de uma função que retorna uma string.
    # Por exemplo, você pode usar esta função para retornar um prompt que o agente de busca de dados
    # usará para obter avaliações de um restaurante específico.
    pass


def register_functions(
    agent: AssistantAgent | ConversableAgent,
    functions: list[LLMFunction] | None = None,
):
    # Registra funções para o agente, se fornecidas.
    if not functions:
        return agent
    for function in functions:
        if function.register_for_llm:
            agent.register_for_llm(
                name=function.name,
                description=function.description,
            )(function.function)
        if function.register_for_execution:
            agent.register_for_execution(name=function.name)(function.function)
    return agent


def create_assistant_agent(
    name: str,
    functions: list[LLMFunction] | None = None,
) -> AssistantAgent:
    # Cria um agente assistente com o nome e funções fornecidas.
    agent = AssistantAgent(
        name,
        system_message=PROMPTS.get(name, "Você é um assistente útil."),
        llm_config=LLM_CONFIG,
    )
    return register_functions(agent, functions)


def create_conversable_agent(
    name: str,
    functions: list[LLMFunction] | None = None,
) -> ConversableAgent:
    # Cria um agente conversável com o nome e funções fornecidas.
    agent = ConversableAgent(
        name,
        system_message=PROMPTS.get(name, "Você é um assistente útil."),
        llm_config=LLM_CONFIG,
    )
    return register_functions(agent, functions)


# Não modifique a assinatura da função "main".
def main(user_query: str):
    load_dotenv()

    # Funções que serão usadas pelos agentes
    tools = [
        LLMFunction(
            name="fetch_restaurant_data",
            description="Obtém as avaliações de um restaurante específico.",
            function=fetch_restaurant_data,
            register_for_llm=True,
            register_for_execution=True,
        ),
        LLMFunction(
            name="calculate_overall_score",
            description="Calcula a pontuação final e retorna a resposta ao usuário.",
            function=calculate_overall_score,
            register_for_llm=True,
            register_for_execution=True,
        ),
    ]

    # O agente principal de entrada/supervisor
    entrypoint_agent = create_conversable_agent(
        "entrypoint_agent",
        tools,
    )

    # Agentes especializados
    data_fetch_agent = create_assistant_agent(
        "data_fetch_agent",
        tools[0:1],
    )
    review_analysis_agent = create_assistant_agent("review_analysis_agent")
    score_agent = create_assistant_agent("score_agent", tools[1:2])

    # Inicia a cadeia de agentes
    entrypoint_agent.initiate_chats(
        [
            {
                "recipient": data_fetch_agent,
                "message": user_query,
                "summary_method": "last_msg",
                "silent": True,
                "max_turns": 2,
            },
            {
                "recipient": review_analysis_agent,
                "message": "Analise os dados da pesquisa anterior.",
                "summary_method": "last_msg",
                "silent": True,
                "max_turns": 1,
            },
            {
                "recipient": score_agent,
                "message": "Calcule a pontuação final com base na análise anterior e retorne a resposta ao usuário.",
                "summary_method": "last_msg",
                "silent": True,
                "max_turns": 2,
            },
        ]
    )


# NÃO modifique o código abaixo.
if __name__ == "__main__":
    assert (
        len(sys.argv) > 1
    ), "Certifique-se de incluir uma consulta para algum restaurante ao executar a função main."
    main(sys.argv[1])
