# with open("sysPrompt.txt",'r') as f:
#     sysPrompt = f.readlines()

# newLis = list()

# for i in sysPrompt:
#     i = i.rstrip("\n")
#     newLis.append(i)

# print(newLis)


with open("RecordedConversation.txt","r",encoding="utf-8") as f:
    recorded_conversation = f.read()


print(recorded_conversation)