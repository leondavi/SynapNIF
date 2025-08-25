-module(synapnif_app).
-behaviour(application).

%% Application callbacks
-export([start/2, stop/1]).

start(_StartType, _StartArgs) ->
    synapnif_sup:start_link().

stop(_State) ->
    ok.
