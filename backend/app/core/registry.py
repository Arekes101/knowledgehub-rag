from app.services.registry_service import RegistryService

registry = None


def initialize_registry():
    global registry

    if registry is None:
        registry = RegistryService()

    return registry


def get_registry():
    return registry