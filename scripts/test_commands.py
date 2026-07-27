from environments.command_manager import CommandManager

manager = CommandManager()

for episode in range(10):

    manager.reset()

    print(manager.get_command())
